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
 * \file generic_block_sparse_attention_kernel_arch20_union.h
 * \brief Mode B (Union, maskType=3) for dav-m200 / Ascend310P.
 *
 * One task = one union group (blockShapeX = 8 query tokens) x one KV head.
 * Rows are packed [token-in-group][head] => taskRows = rowsInUnit * groupSize
 * (<= 64). The 16-row cube pipeline processes one 16-row chunk at a time; a
 * chunk spans 16/groupSize consecutive query tokens, so a gqa=8 chunk covers two
 * tokens and a gqa=2 chunk covers eight.
 *
 * Visibility comes exclusively from the exactMask bitmap
 *   attn_mask [Nkv, G, U*blockY] int32, one word per union-list column,
 *   bit `slot` (0..7) = visibility of the slot-th query token of the group.
 * Position 4*r+j (block r of the union list, token j inside the block) is the
 * column index; sparse_block_count per group selects the explicit list prefix
 * (0 -> the group is skipped and its rows are written as zeros). Residual is
 * disabled and there is no Flash-Decoding (combineTaskNum = 0).
 */
#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH20_UNION_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH20_UNION_H

#include "kernel_operator.h"
#include "gbsa_arch20_common.h"
#include "gbsa_arch20_sync.h"
#include "gbsa_arch20_cube.h"
#include "gbsa_arch20_softmax.h"
#include "gbsa_arch20_rescale.h"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "../arch22/gbsa_arch22_layout_utils.hpp"
#include "../gbsa_sparse_kv_geometry.hpp"

namespace GbsaKernelArch20 {

class GbsaUnionKernelArch20 {
public:
    static constexpr uint32_t UNION_SIZE = 8U;

    __aicore__ inline void operator()(const GbsaKernelParamsArch20& params)
    {
        GET_TILING_DATA_WITH_STRUCT(GbsaTilingArch20, tilingLocal, params.tiling);
        tiling_ = tilingLocal;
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

        // Every core registers the Matmul objects before any early return path
        // (dav-m200 hangs at kernel exit when the Matmul object was never Init'ed).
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
        const uint32_t totalTaskNum = static_cast<uint32_t>(meta->saTotalTaskNum);
        if (coreIdx < totalTaskNum) {
            cube_.ZeroL1(zeroUbF_, zeroScratchGm_, zeroUb_);
            softmax_.InitUnionBuffers(&pipe_);
        }

        // Union has no FD: plain round-robin task split across the fuse cores.
        for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum; taskIdx += coreNum) {
            RunUnionTask(taskIdx);
        }

        cube_.Finish();
        GbsaArch20Sync::StageBarrier();
    }

private:
    // StoreRows reads a 16-row padded-NZ image; a task can span up to 8 units
    // (64 rows), so empty groups are stored 16 rows at a time.
    __aicore__ inline void StoreEmptyTask(const AscendC::GlobalTensor<half>& gO, uint64_t gmOffsetO,
                                          uint64_t tokenStride, uint32_t embed, uint32_t groupSize, uint32_t rows)
    {
        for (uint32_t chunk = 0U; chunk < rows; chunk += Q_ROWS_PAD) {
            const uint32_t rowsThis = MinU32(Q_ROWS_PAD, rows - chunk);
            const uint64_t base = gmOffsetO + static_cast<uint64_t>(chunk / groupSize) * tokenStride;
            rescale_.StoreEmpty(gO, base, tokenStride, embed, groupSize, rowsThis);
        }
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
        gExactMask_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.attenMask));
        gCuSeqLengths_.Init(params.cuSeqLengths, tiling_.qSeqCapacity);
        gSequsedQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        gSequsedKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedKv));
        hasSequsedQ_ = (params.sequsedQ != nullptr);
        gO_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.o), tiling_.totalQTokens * tiling_.numHeads *
                                                                         tiling_.embeddingSize);
        __gm__ uint8_t* user = AscendC::GetUserWorkspace(params.workSpace);
        gP_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(user + tiling_.mm1OutSize));
        zeroScratchGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(user + tiling_.arch20ZeroScratchOffset),
                                       ZERO_SCRATCH_BYTES / sizeof(half));
    }

    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(zeroBuf_, ZERO_SCRATCH_BYTES);
        pipe_.InitBuffer(sBuf_, S_TILE_ELEMS * sizeof(float));
        pipe_.InitBuffer(pBuf_, P_TILE_ELEMS * sizeof(half));
        pipe_.InitBuffer(oBuf_, O_TILE_ELEMS * sizeof(float));
        zeroUb_ = zeroBuf_.Get<half>();
        zeroUbF_ = zeroBuf_.Get<float>();
        sUb_ = sBuf_.Get<float>();
        pUb_ = pBuf_.Get<half>();
        oUb_ = oBuf_.Get<float>();
        softmax_.Init(&pipe_);
        rescale_.Init(&pipe_);
    }

    __aicore__ inline void RunUnionTask(uint32_t taskIdx)
    {
        const uint32_t groupSize = tiling_.groupSize;
        const uint32_t embed = tiling_.embeddingSize;
        const uint32_t qHeads = tiling_.numHeads;
        const uint32_t kvHeads = tiling_.kvHeads;
        const uint32_t blockY = tiling_.blockShapeY;

        // Task = union group x KV head; groups are counted across the batch.
        const uint32_t qUnit = taskIdx / kvHeads;
        const uint32_t kvHeadIdx = taskIdx % kvHeads;
        const uint32_t qHeadStart = kvHeadIdx * groupSize;
        uint32_t batchIdx = 0U;
        uint32_t unitInBatch = qUnit;
        uint32_t accum = 0U;
        for (uint32_t b = 0U; b < tiling_.batch; ++b) {
            const uint32_t storageLen = static_cast<uint32_t>(gCuSeqLengths_.GetValue(static_cast<int64_t>(b + 1U)) -
                                                              gCuSeqLengths_.GetValue(static_cast<int64_t>(b)));
            const uint32_t batchLen =
                hasSequsedQ_ ? static_cast<uint32_t>(gSequsedQ_.GetValue(static_cast<int64_t>(b))) : storageLen;
            const uint32_t unitLen = CeilDivU32(batchLen, UNION_SIZE);
            if (qUnit < accum + unitLen) {
                batchIdx = b;
                unitInBatch = qUnit - accum;
                break;
            }
            accum += unitLen;
        }
        const uint32_t qStorageLen =
            static_cast<uint32_t>(gCuSeqLengths_.GetValue(static_cast<int64_t>(batchIdx + 1U)) -
                                  gCuSeqLengths_.GetValue(static_cast<int64_t>(batchIdx)));
        const uint32_t kvSeqlen = static_cast<uint32_t>(gSequsedKv_.GetValue(static_cast<int64_t>(batchIdx)));
        const uint32_t qSeqlen =
            hasSequsedQ_ ? static_cast<uint32_t>(gSequsedQ_.GetValue(static_cast<int64_t>(batchIdx))) : qStorageLen;
        const uint32_t qTokenInBatch = unitInBatch * UNION_SIZE;
        const uint32_t rowsInUnit = MinU32(UNION_SIZE, qSeqlen > qTokenInBatch ? qSeqlen - qTokenInBatch : 0U);
        const uint32_t taskRows = rowsInUnit * groupSize;
        const uint64_t qStorageToken =
            static_cast<uint64_t>(gCuSeqLengths_.GetValue(static_cast<int64_t>(batchIdx))) + qTokenInBatch;
        const uint64_t gmOffsetQ = TensorOffsetTnd(qStorageToken, qHeadStart, qHeads, embed);
        const uint64_t gmOffsetO = gmOffsetQ;
        const uint64_t tokenStride = static_cast<uint64_t>(qHeads) * embed;

        if (qSeqlen == 0U || kvSeqlen == 0U || rowsInUnit == 0U) {
            const uint32_t rows = taskRows > 0U ? taskRows : groupSize;
            StoreEmptyTask(gO_, gmOffsetO, tokenStride, embed, groupSize, rows);
            return;
        }

        const int64_t sparseIdxBase =
            static_cast<int64_t>(kvHeadIdx) * tiling_.qBlockNum * tiling_.topK +
            static_cast<int64_t>(qUnit) * tiling_.topK;
        const int64_t countOffset = static_cast<int64_t>(kvHeadIdx) * tiling_.qBlockNum + qUnit;
        uint32_t explicitBlockCount = static_cast<uint32_t>(gSparseBlockCount_.GetValue(countOffset));
        explicitBlockCount = MinU32(explicitBlockCount, tiling_.topK);
        if (explicitBlockCount == 0U) {
            const uint32_t rows = taskRows > 0U ? taskRows : groupSize;
            StoreEmptyTask(gO_, gmOffsetO, tokenStride, embed, groupSize, rows);
            return;
        }

        auto gTaskSparseBlockIdx = gSparseBlockIdx_[sparseIdxBase];
        uint32_t validKvTokens = 0U;
        GbsaSparseGeometry::CalcSparseKvSize(gTaskSparseBlockIdx, explicitBlockCount, blockY, kvSeqlen,
                                             validKvTokens);
        const uint32_t kvSLoopNum = CeilDivU32(validKvTokens, KV_TILE_TOKENS);
        if (kvSLoopNum == 0U) {
            const uint32_t rows = taskRows > 0U ? taskRows : groupSize;
            StoreEmptyTask(gO_, gmOffsetO, tokenStride, embed, groupSize, rows);
            return;
        }

        const uint32_t yBlockNum = CeilDivU32(kvSeqlen, blockY);
        const uint32_t strideKVRow = kvHeads * embed;
        // K and V may have different dim0 strides; do not share the K page stride.
        const uint64_t kPageStride =
            tiling_.kStride0 != 0U ? tiling_.kStride0 : static_cast<uint64_t>(tiling_.blockSize) * strideKVRow;
        const uint64_t vPageStride =
            tiling_.vStride0 != 0U ? tiling_.vStride0 : static_cast<uint64_t>(tiling_.blockSize) * strideKVRow;
        const uint32_t pageTokensLog2 = Log2Const(tiling_.blockSize);
        auto gBatchBlockTable = gBlockTable_[static_cast<int64_t>(batchIdx) * tiling_.maxBlocksPerBatch];
        const uint64_t pRelayOffset = static_cast<uint64_t>(AscendC::GetBlockIdx()) * P_TILE_ELEMS;
        // exactMask stride per (kvHead, group): U * blockShapeY words.
        const uint64_t maskGroupStride = static_cast<uint64_t>(tiling_.topK) * blockY;
        const uint64_t maskBase =
            (static_cast<uint64_t>(kvHeadIdx) * tiling_.qBlockNum + qUnit) * maskGroupStride;

        const uint32_t chunkCount = CeilDivU32(taskRows, Q_ROWS_PAD);
        for (uint32_t chunk = 0U; chunk < chunkCount; ++chunk) {
            const uint32_t rowBase = chunk * Q_ROWS_PAD;
            const uint32_t rowsThis = MinU32(Q_ROWS_PAD, taskRows - rowBase);
            cube_.LoadUnionQ(gQ_, gmOffsetQ + static_cast<uint64_t>(rowBase / groupSize) * tokenStride, rowsThis,
                             groupSize, static_cast<uint32_t>(tokenStride));
            softmax_.BeginTask();
            rescale_.BeginTask();
            for (uint32_t tile = 0U; tile < kvSLoopNum; ++tile) {
                const uint32_t tileStart = tile * KV_TILE_TOKENS;
                const uint32_t tileTokens = MinU32(KV_TILE_TOKENS, validKvTokens - tileStart);
                const uint32_t firstSlot = tileStart / blockY;
                const uint32_t blocks = CeilDivU32(tileTokens, blockY);

                // K/V GM rows are [token][kvHead][D]; shift by the kv head's column
                // offset before the per-head L1 zN gather.
                AscendC::GlobalTensor<half> gKHead;
                gKHead.SetGlobalBuffer(kPtr_ + static_cast<uint64_t>(kvHeadIdx) * embed,
                                       static_cast<uint32_t>(tiling_.totalKvTokens * tiling_.kvHeads *
                                                             tiling_.embeddingSize));
                AscendC::GlobalTensor<half> gVHead;
                gVHead.SetGlobalBuffer(vPtr_ + static_cast<uint64_t>(kvHeadIdx) * embed,
                                       static_cast<uint32_t>(tiling_.totalKvTokens * tiling_.kvHeads *
                                                             tiling_.embeddingSize));
                cube_.GatherK(gKHead, gBatchBlockTable, gTaskSparseBlockIdx, firstSlot, blocks, 0U, blockY, strideKVRow,
                              kPageStride, yBlockNum, kvSeqlen, pageTokensLog2, explicitBlockCount, 0U, 0U);
                cube_.GatherV(gVHead, gBatchBlockTable, gTaskSparseBlockIdx, firstSlot, blocks, 0U, blockY, strideKVRow,
                              vPageStride, yBlockNum, kvSeqlen, pageTokensLog2, explicitBlockCount, 0U, 0U);

                cube_.QkRounds(sUb_);
                const uint64_t maskOffset = maskBase + static_cast<uint64_t>(tile) * KV_TILE_TOKENS;
                softmax_.ProcessUnion(sUb_, pUb_, tileTokens, tiling_.scaleValue, gExactMask_[maskOffset], rowBase,
                                      groupSize);

                GbsaArch20Sync::VToMte3();
                AscendC::DataCopy(gP_[pRelayOffset], pUb_, static_cast<int32_t>(P_TILE_ELEMS));
                GbsaArch20Sync::Mte3ToMte2();
                cube_.LoadPFromGm(gP_, pRelayOffset, P_TILE_ELEMS);

                cube_.PvRounds(oUb_);
                rescale_.Accumulate(oUb_, softmax_.AlphaRows(), tile == 0U);
            }
            // Final rows: divide by the running sum (0 for fully masked rows).
            rescale_.Normalize(softmax_.FinalRows());
            rescale_.StoreRows(gO_, gmOffsetO + static_cast<uint64_t>(rowBase / groupSize) * tokenStride,
                               tokenStride, embed, groupSize, rowsThis);
        }
    }

    GbsaTilingArch20 tiling_;
    bool hasSequsedQ_ = false;

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zeroBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oBuf_;
    AscendC::LocalTensor<half> zeroUb_;
    AscendC::LocalTensor<float> zeroUbF_;
    AscendC::LocalTensor<float> sUb_;
    AscendC::LocalTensor<half> pUb_;
    AscendC::LocalTensor<float> oUb_;

    GbsaArch20Cube cube_;
    GbsaArch20Softmax softmax_;
    GbsaArch20Rescale rescale_;

    AscendC::GlobalTensor<half> gQ_;
    AscendC::GlobalTensor<half> gK_;
    AscendC::GlobalTensor<half> gV_;
    __gm__ half* kPtr_ = nullptr;
    __gm__ half* vPtr_ = nullptr;
    AscendC::GlobalTensor<int32_t> gSparseBlockIdx_;
    AscendC::GlobalTensor<int32_t> gSparseBlockCount_;
    AscendC::GlobalTensor<int32_t> gBlockTable_;
    AscendC::GlobalTensor<int32_t> gExactMask_;
    AscendC::GlobalTensor<int32_t> gSequsedQ_;
    AscendC::GlobalTensor<int32_t> gSequsedKv_;
    AscendC::GlobalTensor<half> gO_;
    AscendC::GlobalTensor<half> gP_;
    AscendC::GlobalTensor<half> zeroScratchGm_;
    GbsaKernelArch22::StoragePrefix gCuSeqLengths_;
};

} // namespace GbsaKernelArch20

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH20_UNION_H
