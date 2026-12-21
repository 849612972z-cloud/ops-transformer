/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file generic_block_sparse_attention_kernel_arch20.h
 * \brief Mode A (per-query sparse block attention) main loop for dav-m200 / Ascend310P.
 *
 * One fuse core executes the full chain serially per task:
 *   Q/K/V paged gather (GM -> L1 NZ) -> QK Matmul -> vector online softmax with
 *   causal/residual tail mask -> P cast fp16 + GM relay -> PV Matmul ->
 *   vector O rescale. Flash-Decoding splits the sparse block range across up to
 *   8 cores, writes deterministic fp32 partial O/LSE, then a soft barrier plus a
 *   single ascending-order combine produces the final output.
 *
 * All cores unconditionally register the Matmul objects (dav-m200 exit hang if a
 * core returns with a live-but-unregistered object) and every core reaches the
 * soft barrier when FD is enabled.
 */
#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH20_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH20_H

#include "kernel_operator.h"
#include "gbsa_arch20_common.h"
#include "gbsa_arch20_sync.h"
#include "gbsa_arch20_cube.h"
#include "gbsa_arch20_softmax.h"
#include "gbsa_arch20_rescale.h"
#include "generic_block_sparse_attention_fd_combine_arch20.h"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../arch22/gbsa_arch22_layout_utils.hpp"
#include "../gbsa_sparse_kv_geometry.hpp"

namespace GbsaKernelArch20 {

class GbsaKernelArch20 {
public:
    __aicore__ inline void operator()(const GbsaKernelParamsArch20& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GbsaTilingArch20, tilingLocal, params.tiling);
        FetchTilingData(&tilingLocal, params.metaData);

        __gm__ const GbsaMetadataArch20* meta = reinterpret_cast<__gm__ const GbsaMetadataArch20*>(params.metaData);
        const uint32_t physicalCoreNum = AscendC::GetBlockNum();
        // The causal term participates in the metadata config signature: maskType == 1
        // validates against the causal signature domain, every other mask type against
        // the non-causal domain. A mismatch is a fail-closed early return (no stores).
        const bool metaValid = (tilingLocal.maskType == 1U) ?
                                   GsaFd::ValidateMetadata<true, 0U>(meta, &tilingLocal, physicalCoreNum) :
                                   GsaFd::ValidateMetadata<false, 0U>(meta, &tilingLocal, physicalCoreNum);

        InitGlobalTensors(params);
        InitBuffers();

        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t coreNum = AscendC::GetBlockNum();

        // Every core performs Matmul registration before any early return path
        // (dav-m200 hangs at kernel exit when the high-level Matmul object was never
        // Init'ed, see lightning_indexer_v2_arch20; one Finish per core).
        cube_.Init(&pipe_, reinterpret_cast<const TCubeTiling*>(tiling_.arch20QkTiling),
                   reinterpret_cast<const TCubeTiling*>(tiling_.arch20PvTiling));
        cube_.Register();

        if (!metaValid) {
            // A metadata/tiling mismatch must fail the device task; silently returning
            // would expose stale output. Keep Matmul registration balanced before trap.
            cube_.Finish();
            GbsaArch20Sync::StageBarrier();
            trap();
        }

        const uint32_t metaFlags = static_cast<uint32_t>(meta->fdScheduleFlags);
        const bool fdEnabled =
            tiling_.fdStaticEnabled != 0U && (metaFlags & GbsaMetadata::FD_SCHEDULE_ENABLED) != 0U;
        const bool isFdActive = fdEnabled && coreIdx < static_cast<uint32_t>(meta->fdActiveCoreNum);

        const bool hasWork = fdEnabled ? isFdActive : (coreIdx < totalTaskNum_);
        if (hasWork) {
            // Stale/non-finite L1 bytes would poison masked S columns or zero-weight
            // V rows, so Q/K/V L1 is zeroed once per core through the GM scratch.
            cube_.ZeroL1(zeroUbF_, zeroScratchGm_, zeroUb_);
        }

        if (tiling_.qSeqCapacity != 0U && params.sequsedQ != nullptr) {
            ZeroPaddingTokens(coreIdx, coreNum);
        }

        ProcessTasks(coreIdx, coreNum, fdEnabled, isFdActive, meta);

        GbsaArch20Sync::StageBarrier();
        if (fdEnabled) {
            // All cores (active, idle and combine-only) reach the soft barrier.
            // The partial GM stores must be complete before this core's arrival so
            // the combine reads final values (bit-identical double runs).
            GbsaArch20Sync::Mte3ToS();
            GbsaArch20Sync::SoftBarrier(barrierGm_, barrierUb_, coreNum);
            GbsaArch20Sync::StageBarrier();
            combine_.Run(meta, &tiling_, gPartialLse_, gPartialO_, gO_, gCuSeqLengths_, gSequsedQ_, hasSequsedQ_,
                         coreIdx);
        }
        cube_.Finish();
        GbsaArch20Sync::StageBarrier();
    }

private:
    __aicore__ inline void FetchTilingData(const GbsaTilingArch20* tilingData, GM_ADDR metaData)
    {
        tiling_ = *tilingData;
        __gm__ const GbsaMetadataArch20* meta = reinterpret_cast<__gm__ const GbsaMetadataArch20*>(metaData);
        totalTaskNum_ = static_cast<uint32_t>(meta->saTotalTaskNum);
    }

    __aicore__ inline void InitGlobalTensors(const GbsaKernelParamsArch20& params)
    {
        gQ_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.q), tiling_.totalQTokens * tiling_.numHeads *
                                                                         tiling_.embeddingSize);
        gK_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.k), tiling_.totalKvTokens * tiling_.kvHeads *
                                                                         tiling_.embeddingSize);
        kPtr_ = reinterpret_cast<__gm__ half*>(params.k);
        vPtr_ = reinterpret_cast<__gm__ half*>(params.v);
        gV_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.v), tiling_.totalKvTokens * tiling_.kvHeads *
                                                                         tiling_.embeddingSize);
        gSparseBlockIdx_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockIdx));
        if (params.sparseBlockCount != nullptr) {
            gSparseBlockCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockCount));
        }
        if (params.blockTable != nullptr) {
            gBlockTable_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.blockTable));
        }
        gCuSeqLengths_.Init(params.cuSeqLengths, tiling_.qSeqCapacity);
        gSequsedQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        if (params.sequsedKv != nullptr) {
            gSequsedKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedKv));
        }
        hasSequsedQ_ = (params.sequsedQ != nullptr);
        gO_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.o), tiling_.totalQTokens * tiling_.numHeads *
                                                                         tiling_.embeddingSize);
        __gm__ uint8_t* user = AscendC::GetUserWorkspace(params.workSpace);
        gPartialLse_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(user + tiling_.fdPartialLseOffset));
        gPartialO_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(user + tiling_.fdPartialOOffset));
        gP_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(user));
        zeroScratchGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(user + tiling_.arch20ZeroScratchOffset +
                                           static_cast<uint64_t>(AscendC::GetBlockIdx()) * ZERO_SCRATCH_BYTES),
            ZERO_SCRATCH_BYTES / sizeof(half));
        barrierGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(user + tiling_.arch20BarrierOffset),
                                   BARRIER_WORDS_PER_CORE * 8U);
    }

    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(zeroBuf_, ZERO_SCRATCH_BYTES);
        pipe_.InitBuffer(barrierBuf_, BARRIER_WORDS_PER_CORE * 8U * sizeof(int32_t));
        pipe_.InitBuffer(sBuf_, S_TILE_ELEMS * sizeof(float));
        pipe_.InitBuffer(pBuf_, P_TILE_ELEMS * sizeof(half));
        pipe_.InitBuffer(oBuf_, O_TILE_ELEMS * sizeof(float));
        zeroUb_ = zeroBuf_.Get<half>();
        zeroUbF_ = zeroBuf_.Get<float>();
        barrierUb_ = barrierBuf_.Get<int32_t>();
        sUb_ = sBuf_.Get<float>();
        pUb_ = pBuf_.Get<half>();
        oUb_ = oBuf_.Get<float>();
        softmax_.Init(&pipe_);
        rescale_.Init(&pipe_);
        // The combine buffers are allocated unconditionally: dav-m200 has no
        // per-arch dynamic UB allocation window after the first use.
        combine_.Init(&pipe_);
    }

    // Storage tokens beyond sequsedQ must be zeroed (source parity); tasks only
    // cover actual tokens, so padding rows would otherwise stay untouched.
    __aicore__ inline void ZeroPaddingTokens(uint32_t coreIdx, uint32_t coreNum)
    {
        const uint32_t groupSize = tiling_.groupSize;
        const uint64_t headStride = tiling_.embeddingSize;
        uint64_t paddingTask = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < tiling_.batch; ++batchIdx) {
            const int64_t storageStart = gCuSeqLengths_.GetValue(batchIdx);
            const int64_t storageEnd = gCuSeqLengths_.GetValue(batchIdx + 1U);
            const int64_t actualLen = static_cast<int64_t>(gSequsedQ_.GetValue(batchIdx));
            if (storageStart < 0 || storageEnd < storageStart || actualLen < 0) {
                continue;
            }
            const int64_t storageLen = storageEnd - storageStart;
            const int64_t clippedLen = actualLen < storageLen ? actualLen : storageLen;
            for (int64_t token = clippedLen; token < storageLen; ++token) {
                for (uint32_t kvHead = 0U; kvHead < tiling_.kvHeads; ++kvHead, ++paddingTask) {
                    if ((paddingTask % coreNum) != coreIdx) {
                        continue;
                    }
                    const uint64_t tokenStorage = static_cast<uint64_t>(storageStart + token);
                    const uint64_t baseOffset =
                        TensorOffsetTnd(tokenStorage, kvHead * groupSize, tiling_.numHeads, tiling_.embeddingSize);
                    rescale_.StoreEmpty(gO_, baseOffset, headStride, headStride, groupSize, groupSize);
                }
            }
        }
        GbsaArch20Sync::StageBarrier();
    }

    __aicore__ inline void ProcessTasks(uint32_t coreIdx, uint32_t coreNum, bool fdEnabled, bool isFdActive,
                                        __gm__ const GbsaMetadataArch20* meta)
    {
        uint32_t taskLoopStart = coreIdx;
        uint32_t taskLoopEnd = totalTaskNum_;
        uint32_t taskLoopStep = coreNum;
        uint32_t scheduleFirstBlock = 0U;
        uint32_t scheduleLastBlock = 0U;
        if (fdEnabled) {
            taskLoopStart = totalTaskNum_;
            taskLoopEnd = totalTaskNum_;
            taskLoopStep = 1U;
            if (isFdActive) {
                const __gm__ GbsaMetadata::DecodeSchedule& schedule = meta->decodeSchedules[coreIdx];
                taskLoopStart = static_cast<uint32_t>(schedule.baseTaskStart);
                taskLoopEnd = static_cast<uint32_t>(schedule.baseTaskEnd);
                scheduleFirstBlock = static_cast<uint32_t>(schedule.firstBlockStart);
                scheduleLastBlock = static_cast<uint32_t>(schedule.lastBlockEnd);
            }
        }

        GsaFd::TaskStorageCursor taskCursor;
        for (uint32_t taskIdx = taskLoopStart; taskIdx < taskLoopEnd; taskIdx += taskLoopStep) {
            uint32_t fdPartialTaskId = 0U;
            uint32_t fdPartialCount = 0U;
            const bool isFdPartial =
                fdEnabled && GsaFd::FindPartialTask(meta, taskIdx, coreIdx, fdPartialTaskId, fdPartialCount);
            uint32_t rawBegin = (fdEnabled && taskIdx == taskLoopStart) ? scheduleFirstBlock : 0U;

            uint32_t qStorageToken = 0U;
            uint32_t qTokenInBatch = 0U;
            uint32_t batchIdx = 0U;
            uint32_t kvHeadIdx = 0U;
            if (!taskCursor.Decode(taskIdx, tiling_.kvHeads, tiling_.batch, gCuSeqLengths_, gSequsedQ_, hasSequsedQ_,
                                   qStorageToken, qTokenInBatch, batchIdx, kvHeadIdx)) {
                continue;
            }
            RunTask(taskIdx, taskLoopEnd, rawBegin, scheduleLastBlock, fdEnabled, isFdPartial, fdPartialTaskId,
                    batchIdx, qTokenInBatch, qStorageToken, kvHeadIdx);
        }
    }

    __aicore__ inline void RunTask(uint32_t taskIdx, uint32_t taskLoopEnd, uint32_t rawBeginIn,
                                   uint32_t scheduleLastBlock, bool fdEnabled, bool isFdPartial,
                                   uint32_t fdPartialTaskId, uint32_t batchIdx, uint32_t qTokenInBatch,
                                   uint32_t qStorageToken, uint32_t kvHeadIdx)
    {
        const uint32_t groupSize = tiling_.groupSize;
        const uint32_t embed = tiling_.embeddingSize;
        const uint32_t qHeads = tiling_.numHeads;
        const uint32_t kvHeads = tiling_.kvHeads;
        const uint32_t blockY = tiling_.blockShapeY;
        const bool causal = (tiling_.maskType == 1U);

        const uint32_t qStorageLen = static_cast<uint32_t>(gCuSeqLengths_.GetValue(static_cast<int64_t>(batchIdx + 1U)) -
                                                           gCuSeqLengths_.GetValue(static_cast<int64_t>(batchIdx)));
        const uint32_t kvSeqlen = static_cast<uint32_t>(gSequsedKv_.GetValue(static_cast<int64_t>(batchIdx)));
        const uint32_t qSeqlen =
            hasSequsedQ_ ? static_cast<uint32_t>(gSequsedQ_.GetValue(static_cast<int64_t>(batchIdx))) : qStorageLen;
        const uint64_t gmOffsetQ = TensorOffsetTnd(qStorageToken, kvHeadIdx * groupSize, qHeads, embed);
        const uint64_t gmOffsetO = gmOffsetQ;
        const uint64_t headStride = embed;

        if (qSeqlen == 0U || kvSeqlen == 0U || (causal && kvSeqlen < qSeqlen) || groupSize == 0U) {
            WriteEmptyTask(isFdPartial, fdPartialTaskId, gmOffsetO, headStride, groupSize);
            return;
        }

        const uint32_t globalQBlock = GsaFd::StorageQBlock(gCuSeqLengths_, batchIdx, qTokenInBatch, qStorageToken,
                                                           tiling_.blockShapeX);
        const int64_t sparseIdxBase =
            static_cast<int64_t>(kvHeadIdx) * tiling_.qBlockNum * tiling_.topK +
            static_cast<int64_t>(globalQBlock) * tiling_.topK;
        uint32_t explicitBlockCount = tiling_.topK;
        if (tiling_.qBlockNum != 0U) {
            const int64_t countOffset = static_cast<int64_t>(kvHeadIdx) * tiling_.qBlockNum + globalQBlock;
            const int32_t count = gSparseBlockCount_.GetValue(countOffset);
            explicitBlockCount = count > 0 ? static_cast<uint32_t>(count) : 0U;
            explicitBlockCount = MinU32(explicitBlockCount, tiling_.topK);
        }

        const uint32_t visibleKvEnd = causal ? (kvSeqlen - qSeqlen + qTokenInBatch + 1U) : kvSeqlen;
        uint32_t virtualBlockCount = explicitBlockCount;
        uint32_t residualBlockId = 0U;
        if (tiling_.residualBlockMode == 1U) {
            residualBlockId = visibleKvEnd / blockY;
            virtualBlockCount += static_cast<uint32_t>((visibleKvEnd % blockY) != 0U);
        }
        uint32_t rawBegin = rawBeginIn;
        uint32_t rawEnd = virtualBlockCount;
        if (fdEnabled) {
            rawBegin = MinU32(rawBegin, virtualBlockCount);
            if (taskIdx + 1U == taskLoopEnd) {
                rawEnd = MinU32(scheduleLastBlock, virtualBlockCount);
            }
        }

        uint32_t validKvTokens = 0U;
        auto gTaskSparseBlockIdx = gSparseBlockIdx_[sparseIdxBase];
        if (tiling_.residualBlockMode == 1U) {
            GbsaSparseGeometry::CalcSparseKvSize<true>(gTaskSparseBlockIdx, explicitBlockCount, rawBegin, rawEnd,
                                                       blockY, visibleKvEnd, validKvTokens);
        } else {
            GbsaSparseGeometry::CalcSparseKvSize<false>(gTaskSparseBlockIdx, explicitBlockCount, rawBegin, rawEnd,
                                                        blockY, visibleKvEnd, validKvTokens);
        }
        const uint32_t kvSLoopNum = CeilDivU32(validKvTokens, KV_TILE_TOKENS);
        if (kvSLoopNum == 0U) {
            WriteEmptyTask(isFdPartial, fdPartialTaskId, gmOffsetO, headStride, groupSize);
            return;
        }

        const uint32_t explicitBegin = MinU32(rawBegin, explicitBlockCount);
        const uint32_t yBlockNum = CeilDivU32(visibleKvEnd, blockY);
        const uint32_t strideKVRow = kvHeads * embed;
        // K and V may have different dim0 strides (e.g. a padded V cache); they must
        // not share the K page stride.
        const uint64_t kPageStride =
            tiling_.kStride0 != 0U ? tiling_.kStride0 : static_cast<uint64_t>(tiling_.blockSize) * strideKVRow;
        const uint64_t vPageStride =
            tiling_.vStride0 != 0U ? tiling_.vStride0 : static_cast<uint64_t>(tiling_.blockSize) * strideKVRow;
        const uint32_t pageTokensLog2 = Log2Const(tiling_.blockSize);
        auto gBatchBlockTable = gBlockTable_[static_cast<int64_t>(batchIdx) * tiling_.maxBlocksPerBatch];
        auto gExplicitIdx = gSparseBlockIdx_[sparseIdxBase + static_cast<int64_t>(explicitBegin)];

        cube_.LoadQ(gQ_, gmOffsetQ, groupSize);
        softmax_.BeginTask();
        rescale_.BeginTask();

        // P relay slot: per-core 16 KiB inside the (unused on arch20) S region.
        const uint64_t pRelayOffset = static_cast<uint64_t>(AscendC::GetBlockIdx()) * P_TILE_ELEMS;
        for (uint32_t tile = 0U; tile < kvSLoopNum; ++tile) {
            const uint32_t tileStart = tile * KV_TILE_TOKENS;
            const uint32_t tileTokens = MinU32(KV_TILE_TOKENS, validKvTokens - tileStart);
            const uint32_t virtualFirst = rawBegin + tileStart / blockY;
            const uint32_t blocksTotal = CeilDivU32(tileTokens, blockY);
            const uint32_t explicitAvail = virtualFirst < explicitBlockCount ? (explicitBlockCount - virtualFirst) : 0U;
            const uint32_t explicitInTile = MinU32(blocksTotal, explicitAvail);
            const uint32_t residualRows = blocksTotal > explicitInTile ? (tileTokens - explicitInTile * blockY) : 0U;
            const uint32_t firstSlotRel = explicitInTile != 0U ? (virtualFirst - explicitBegin) : 0U;

            // K/V GM rows are [token][kvHead][D]; the L1 zN image covers one kv head's
            // D columns, so shift the base by kvHeadIdx * embed (previously the second
            // kv head gathered head 0's columns).
            AscendC::GlobalTensor<half> gKHead;
            gKHead.SetGlobalBuffer(kPtr_ + static_cast<uint64_t>(kvHeadIdx) * embed,
                                   static_cast<uint32_t>(tiling_.totalKvTokens * tiling_.kvHeads *
                                                         tiling_.embeddingSize));
            AscendC::GlobalTensor<half> gVHead;
            gVHead.SetGlobalBuffer(vPtr_ + static_cast<uint64_t>(kvHeadIdx) * embed,
                                   static_cast<uint32_t>(tiling_.totalKvTokens * tiling_.kvHeads *
                                                         tiling_.embeddingSize));
            cube_.EnsureKL1Initialized(tileTokens, zeroScratchGm_);
            cube_.GatherK(gKHead, gBatchBlockTable, gExplicitIdx, firstSlotRel, explicitInTile, 0U, blockY, strideKVRow,
                          kPageStride, yBlockNum, kvSeqlen, pageTokensLog2, explicitBlockCount, residualBlockId,
                          residualRows);
            cube_.CommitKL1Coverage(tileTokens);
            cube_.EnsureVL1Initialized(tileTokens, zeroScratchGm_);
            cube_.GatherV(gVHead, gBatchBlockTable, gExplicitIdx, firstSlotRel, explicitInTile, 0U, blockY, strideKVRow,
                          vPageStride, yBlockNum, kvSeqlen, pageTokensLog2, explicitBlockCount, residualBlockId,
                          residualRows);

            cube_.QkRounds(sUb_, tileTokens);
            softmax_.Process(sUb_, pUb_, tileTokens, tiling_.scaleValue);

            // P relay: fp16 NZ UB -> raw NZ GM -> raw NZ L1 (probe-proven route).
            // Relay only the active columns; LoadPFromGm keeps the L1 tail zero.
            const uint32_t activeElems = RoundUpU32(tileTokens, 16U) * Q_ROWS_PAD;
            GbsaArch20Sync::VToMte3();
            AscendC::DataCopy(gP_[pRelayOffset], pUb_, static_cast<int32_t>(activeElems));
            GbsaArch20Sync::Mte3ToMte2();
            cube_.LoadPFromGm(gP_, pRelayOffset, activeElems, zeroScratchGm_);

            cube_.PvRounds(oUb_);
            // Accumulate reads the interleaved (lane 2r) alpha directly. The first
            // tile only copies O_tmp, so avoid the alpha broadcast entirely.
            if (tile == 0U) {
                rescale_.AccumulateFirst(oUb_);
            } else {
                rescale_.Accumulate(oUb_, softmax_.Alpha());
            }
        }

        // O = sum(exp(S-m)V) is unnormalized until the last tile: divide by the
        // running sum (0 for an empty row) and, for FD partials, also ship the
        // m + ln(l) partial LSE. This mirrors the source RescaleO last-tile path.
        if (isFdPartial) {
            // PartialLse() and FinalRows() both return the same UB row buffer: the O
            // normalization must consume the inverse-sum image first, then the partial
            // LSE (m + ln l) is rebuilt and shipped. Building the LSE before Normalize
            // left StorePartial writing 1/l instead of the LSE, which scrambled the
            // combine weights.
            rescale_.NormalizeInterleaved(softmax_.InvSumInterleaved());
            const AscendC::LocalTensor<float> lseVec = softmax_.PartialLse();
            const uint64_t partialOOffset = static_cast<uint64_t>(fdPartialTaskId) * groupSize * embed;
            const uint64_t partialLseOffset = static_cast<uint64_t>(fdPartialTaskId) * tiling_.fdLseSubStride;
            rescale_.StorePartial(gPartialO_, gPartialLse_, partialOOffset, partialLseOffset, lseVec, groupSize);
        } else {
            rescale_.NormalizeInterleaved(softmax_.InvSumInterleaved());
            rescale_.StoreRows(gO_, gmOffsetO, headStride, headStride, groupSize, groupSize);
        }
    }

    __aicore__ inline void WriteEmptyTask(bool isFdPartial, uint32_t fdPartialTaskId, uint64_t gmOffsetO,
                                          uint64_t headStride, uint32_t groupSize)
    {
        if (isFdPartial) {
            const uint64_t partialOOffset = static_cast<uint64_t>(fdPartialTaskId) * groupSize * tiling_.embeddingSize;
            const uint64_t partialLseOffset = static_cast<uint64_t>(fdPartialTaskId) * tiling_.fdLseSubStride;
            rescale_.WriteNeutralPartial(gPartialO_, gPartialLse_, partialOOffset, partialLseOffset, groupSize);
        } else {
            rescale_.StoreEmpty(gO_, gmOffsetO, headStride, headStride, groupSize, groupSize);
        }
    }

    __gm__ half* kPtr_ = nullptr;
    __gm__ half* vPtr_ = nullptr;
    GbsaTilingArch20 tiling_;
    uint32_t totalTaskNum_ = 0U;
    bool hasSequsedQ_ = false;

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zeroBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> barrierBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oBuf_;
    AscendC::LocalTensor<half> zeroUb_;
    AscendC::LocalTensor<float> zeroUbF_;
    AscendC::LocalTensor<int32_t> barrierUb_;

    GbsaArch20Cube cube_;
    GbsaArch20Softmax softmax_;
    GbsaArch20Rescale rescale_;
    GbsaFdCombineArch20 combine_;

    AscendC::LocalTensor<float> sUb_;
    AscendC::LocalTensor<half> pUb_;
    AscendC::LocalTensor<float> oUb_;

    AscendC::GlobalTensor<half> gQ_;
    AscendC::GlobalTensor<half> gK_;
    AscendC::GlobalTensor<half> gV_;
    AscendC::GlobalTensor<int32_t> gSparseBlockIdx_;
    AscendC::GlobalTensor<int32_t> gSparseBlockCount_;
    AscendC::GlobalTensor<int32_t> gBlockTable_;
    AscendC::GlobalTensor<int32_t> gSequsedQ_;
    AscendC::GlobalTensor<int32_t> gSequsedKv_;
    AscendC::GlobalTensor<half> gO_;
    AscendC::GlobalTensor<half> gP_;
    AscendC::GlobalTensor<float> gPartialLse_;
    AscendC::GlobalTensor<float> gPartialO_;
    AscendC::GlobalTensor<half> zeroScratchGm_;
    AscendC::GlobalTensor<int32_t> barrierGm_;
    GbsaKernelArch22::StoragePrefix gCuSeqLengths_;
};

} // namespace GbsaKernelArch20

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH20_H
