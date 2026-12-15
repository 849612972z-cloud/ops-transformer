/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LIGHTNING_INDEXER_V2_KERNEL_ARCH20_H
#define LIGHTNING_INDEXER_V2_KERNEL_ARCH20_H

#include "kernel_operator.h"
#include "lightning_indexer_v2_service_cube_arch20.h"
#include "lightning_indexer_v2_service_vector_arch20.h"
#include "../lightning_indexer_v2_metadata_arch20.h"

namespace LIV2Arch20 {
using namespace AscendC;
using namespace optiling;

struct LiV2QTile {
    uint32_t word0 = 0;
    uint32_t word1 = 0;
};

struct LiV2Batch {
    uint32_t word[LI20FIX2_BATCH_WORDS] = {};
};

class LiV2Arch20Main {
public:
    __aicore__ inline void Init(__gm__ uint8_t* q, __gm__ uint8_t* k, __gm__ uint8_t* w,
                                __gm__ uint8_t* cuSeqlensQ, __gm__ uint8_t* sequsedK,
                                __gm__ uint8_t* cmpResidualK, __gm__ uint8_t* blockTable,
                                __gm__ uint8_t* metadata, __gm__ uint8_t* sparseIndices,
                                __gm__ uint8_t* userWorkspace, LIV2TilingData* tiling, TPipe* pipe)
    {
        pipe_ = pipe;
        coreId_ = GetBlockIdx();
        coreNum_ = tiling->usedCoreNum;
        batchSize_ = tiling->bSize;
        totalQuery_ = tiling->s1Size;
        blockSize_ = tiling->blockSize;
        maxBlockNumPerBatch_ = tiling->maxBlockNumPerBatch;
        physicalBlockNum_ = tiling->physicalBlockNum;
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q),
                                 static_cast<uint64_t>(totalQuery_) * 4U * 128U);
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k),
                               static_cast<uint64_t>(physicalBlockNum_) * blockSize_ * 128U);
        weightsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w),
                                   static_cast<uint64_t>(totalQuery_) * 4U);
        cuQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(cuSeqlensQ), batchSize_ + 1U);
        seqKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(sequsedK), batchSize_);
        residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(cmpResidualK), batchSize_);
        blockTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable),
                                      static_cast<uint64_t>(batchSize_) * maxBlockNumPerBatch_);
        metadataGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(metadata),
                                    Li20Fix2AlignedWords(coreNum_));
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseIndices),
                                  static_cast<uint64_t>(totalQuery_) * TOPK_ITEMS);
        const uint32_t partialArrayBytes = Li20Fix2PartialArrayBytes(coreNum_);
        partialValuesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace),
                                         partialArrayBytes / sizeof(float));
        partialIndicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWorkspace + partialArrayBytes),
                                          partialArrayBytes / sizeof(int32_t));
        barrierGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWorkspace + 2U * partialArrayBytes),
                                   Li20Fix2BarrierWords(coreNum_));
        tiling_ = tiling;
        InitBuffers();
        cube_.Init(pipe_, queryGm_, keyGm_, reinterpret_cast<const TCubeTiling*>(tiling->mmTiling),
                   physicalBlockNum_, blockSize_, maxBlockNumPerBatch_, tiling->keyStride0);
    }

    __aicore__ inline void Process()
    {
        LoadAndValidateMetadata();
        ProcessFullTiles();
        ProcessSmallTasks();
        // Idle cores never reach StageQuery, but the high-level Matmul object
        // still has to be Init'ed before return (dav-m200 exit hang otherwise).
        cube_.EnsureMatmulRegistered();
        // D-30 fix: exactly one mm.End() per core, after all segments/halves.
        // Per-half / per-segment Finish() re-Init'ed the Matmul and left an
        // unconsumed HardEvent token that hung the next kernel on this core.
        cube_.Finish();
        // All cores derive this decision from the same validated descriptors.
        // Full and direct tiles write final rows. Only partial tiles exchange GM data.
        PipeBarrier<PIPE_ALL>();
        if (hasPartialTiles_) {
            SyncAll(barrierGm_, syncUb_, coreNum_);
        }
        PipeBarrier<PIPE_ALL>();
        RunDeterministicLD();
    }

private:
    __aicore__ inline void InitBuffers()
    {
        pipe_->InitBuffer(arenaBuf_, ARENA_BYTES);
        pipe_->InitBuffer(headerBuf_, LI20FIX2_HEADER_WORDS * sizeof(uint32_t));
        pipe_->InitBuffer(coreBuf_, LI20FIX2_CORE_WORDS * sizeof(uint32_t));
        pipe_->InitBuffer(qTileBuf_, 4U * LI20FIX2_QTILE_WORDS * sizeof(uint32_t));
        pipe_->InitBuffer(batchBuf_, LI20FIX2_BATCH_WORDS * sizeof(uint32_t));
        pipe_->InitBuffer(cuQBuf_, 128U * sizeof(uint32_t));
        pipe_->InitBuffer(seqKBuf_, 128U * sizeof(uint32_t));
        pipe_->InitBuffer(residualBuf_, 128U * sizeof(uint32_t));
        pipe_->InitBuffer(pageTableBuf_, 128U * sizeof(int32_t));
        pipe_->InitBuffer(weightBuf_, 8U * sizeof(float));
        pipe_->InitBuffer(indexBuf_, TOPK_ITEMS * sizeof(int32_t));
        pipe_->InitBuffer(syncBuf_, coreNum_ * 8U * sizeof(int32_t));
        arena_ = arenaBuf_.Get<uint8_t>();
        headerUb_ = headerBuf_.Get<uint32_t>();
        coreUb_ = coreBuf_.Get<uint32_t>();
        qTileUb_ = qTileBuf_.Get<uint32_t>();
        batchUb_ = batchBuf_.Get<uint32_t>();
        cuQUb_ = cuQBuf_.Get<uint32_t>();
        seqKUb_ = seqKBuf_.Get<uint32_t>();
        residualUb_ = residualBuf_.Get<uint32_t>();
        pageTableUb_ = pageTableBuf_.Get<int32_t>();
        weightUb_ = weightBuf_.Get<float>();
        globalIndices_ = indexBuf_.Get<int32_t>();
        syncUb_ = syncBuf_.Get<int32_t>();
        ArithProgression<int32_t>(globalIndices_, 0, 1, TOPK_ITEMS);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Require(bool condition)
    {
        if (!condition) {
            LiV2Fatal();
        }
    }

    __aicore__ inline uint32_t ComputeScheduleHashUb()
    {
        uint32_t hash = 2166136261U;
        hash = Li20Fix2HashWord(hash, LI20FIX2_MAGIC);
        hash = Li20Fix2HashWord(hash, LI20FIX2_ABI_VERSION);
        hash = Li20Fix2HashWord(hash, coreNum_);
        hash = Li20Fix2HashWord(hash, batchSize_);
        hash = Li20Fix2HashWord(hash, LI20FIX2_LAYOUT_ATTR);
        for (uint32_t i = 0; i <= batchSize_; ++i) {
            hash = Li20Fix2HashWord(hash, cuQUb_.GetValue(i));
        }
        for (uint32_t i = 0; i < batchSize_; ++i) {
            hash = Li20Fix2HashWord(hash, seqKUb_.GetValue(i));
            hash = Li20Fix2HashWord(hash, residualUb_.GetValue(i));
        }
        return hash;
    }

    __aicore__ inline LiV2QTile LoadQTile(uint32_t index)
    {
        const uint32_t group = index / 4U;
        const uint32_t slot = index % 4U;
        const uint32_t wordOffset = Li20Fix2QTileOffset(coreNum_) + group * 4U * LI20FIX2_QTILE_WORDS;
        CopyWords(qTileUb_, metadataGm_[wordOffset], 4U * LI20FIX2_QTILE_WORDS);
        LiV2QTile tile;
        tile.word0 = qTileUb_.GetValue(slot * 2U);
        tile.word1 = qTileUb_.GetValue(slot * 2U + 1U);
        return tile;
    }

    __aicore__ inline LiV2Batch LoadBatch(uint32_t index)
    {
        const uint32_t wordOffset = Li20Fix2BatchOffset(coreNum_) + index * LI20FIX2_BATCH_WORDS;
        CopyWords(batchUb_, metadataGm_[wordOffset], LI20FIX2_BATCH_WORDS);
        LiV2Batch batch;
        for (uint32_t i = 0; i < LI20FIX2_BATCH_WORDS; ++i) {
            batch.word[i] = batchUb_.GetValue(i);
        }
        return batch;
    }

    __aicore__ inline uint32_t VisibleGroups(const LiV2Batch& batch, uint32_t qStart, uint32_t row)
    {
        const int64_t originalRight = static_cast<int64_t>(batch.word[LI20B_ORIGINAL_L]) -
                                      static_cast<int64_t>(batch.word[LI20B_QLEN]) +
                                      static_cast<int64_t>(qStart) + static_cast<int64_t>(row) + 1;
        if (originalRight <= 0 || batch.word[LI20B_SEQUSED_K] == 0U) {
            return 0U;
        }
        const uint32_t groups = static_cast<uint32_t>(originalRight / 4);
        return groups < batch.word[LI20B_SEQUSED_K] ? groups : batch.word[LI20B_SEQUSED_K];
    }

    __aicore__ inline uint32_t MaxTileGroups(const LiV2Batch& batch, const LiV2QTile& tile)
    {
        const uint32_t rows = Li20Fix2QQRows(tile.word0);
        return VisibleGroups(batch, Li20Fix2QQStart(tile.word0), rows - 1U);
    }

    __aicore__ inline void LoadAndValidateMetadata()
    {
        Require(coreId_ < coreNum_ && coreNum_ != 0U && coreNum_ <= 32U);
        CopyWords(headerUb_, metadataGm_, LI20FIX2_HEADER_WORDS);
        CopyWords(coreUb_, metadataGm_[Li20Fix2CoreOffset() + coreId_ * LI20FIX2_CORE_WORDS],
                  LI20FIX2_CORE_WORDS);
        CopyU32WithTail(cuQUb_, cuQGm_, batchSize_ + 1U, 128U);
        CopyU32WithTail(seqKUb_, seqKGm_, batchSize_, 128U);
        CopyU32WithTail(residualUb_, residualGm_, batchSize_, 128U);

        Require(headerUb_.GetValue(LI20H_MAGIC) == LI20FIX2_MAGIC);
        Require(headerUb_.GetValue(LI20H_ABI_VERSION) == LI20FIX2_ABI_VERSION);
        Require(headerUb_.GetValue(LI20H_HEADER_WORDS) == LI20FIX2_HEADER_WORDS);
        Require(headerUb_.GetValue(LI20H_ALIGNED_WORDS) == Li20Fix2AlignedWords(coreNum_));
        Require(headerUb_.GetValue(LI20H_NPU_ARCH) == LI20FIX2_NPU_ARCH);
        Require(headerUb_.GetValue(LI20H_CORE_NUM) == coreNum_);
        Require(headerUb_.GetValue(LI20H_BATCH_SIZE) == batchSize_);
        // tiling->s1Size is the static query/weights/output row capacity (q.shape[0]),
        // which may exceed the live token count cu_q[B] when trailing requests have
        // q_len=0 (graph padding bucket). Every tile row is bounded by cu_q[B].
        Require(headerUb_.GetValue(LI20H_TOTAL_QUERY) >= 1U &&
                headerUb_.GetValue(LI20H_TOTAL_QUERY) <= totalQuery_);
        Require(headerUb_.GetValue(LI20H_QTILE_COUNT) <= LI20FIX2_MAX_QTILES);
        Require(headerUb_.GetValue(LI20H_CORE_OFFSET) == Li20Fix2CoreOffset());
        Require(headerUb_.GetValue(LI20H_BATCH_OFFSET) == Li20Fix2BatchOffset(coreNum_));
        Require(headerUb_.GetValue(LI20H_QTILE_OFFSET) == Li20Fix2QTileOffset(coreNum_));
        Require(headerUb_.GetValue(LI20H_QTILE_CAPACITY) == LI20FIX2_MAX_QTILES);
        Require(headerUb_.GetValue(LI20H_BATCH_CAPACITY) == LI20FIX2_MAX_BATCH);
        Require(headerUb_.GetValue(LI20H_SMALL_S1) == LI20FIX2_SMALL_S1);
        Require(headerUb_.GetValue(LI20H_FULL_S1) == LI20FIX2_FULL_S1);
        Require(headerUb_.GetValue(LI20H_S2_TASK) == LI20FIX2_S2_TASK);
        Require(headerUb_.GetValue(LI20H_CUBE_N) == LI20FIX2_CUBE_N);
        Require(headerUb_.GetValue(LI20H_TOPK) == LI20FIX2_TOPK);
        Require(headerUb_.GetValue(LI20H_RETURN_VALUE) == 0U);
        Require(headerUb_.GetValue(LI20H_LAYOUT_ATTR) == LI20FIX2_LAYOUT_ATTR);
        Require(headerUb_.GetValue(LI20H_FLAGS) == LI20FIX2_FLAGS);
        Require(headerUb_.GetValue(LI20H_PARTIAL_CORE_STRIDE) == LI20FIX2_PARTIAL_CORE_STRIDE_BYTES);
        Require(headerUb_.GetValue(LI20H_PARTIAL_QTILE_STRIDE) == Li20Fix2PartialQTileStrideBytes(coreNum_));
        Require(headerUb_.GetValue(LI20H_PARTIAL_WORKSPACE_BYTES) == Li20Fix2PartialWorkspaceBytes(coreNum_));
        Require(headerUb_.GetValue(LI20H_BARRIER_WORDS) == Li20Fix2BarrierWords(coreNum_));
        Require(headerUb_.GetValue(LI20H_MATMUL_TILING_ID) == LI20FIX2_MATMUL_TILING_ID);
        Require(headerUb_.GetValue(LI20H_SOURCE_TASK_TYPE) == LI20FIX2_SOURCE_EXPLICIT_CUBE);
        for (uint32_t i = LI20H_RESERVED_BEGIN; i < LI20FIX2_HEADER_WORDS; ++i) {
            Require(headerUb_.GetValue(i) == 0U);
        }
        const uint32_t expectedHash = ComputeScheduleHashUb();
        Require(headerUb_.GetValue(LI20H_SCHEDULE_HASH) == expectedHash);
        Require(cuQUb_.GetValue(0) == 0U &&
                cuQUb_.GetValue(batchSize_) == headerUb_.GetValue(LI20H_TOTAL_QUERY));
        for (uint32_t b = 0; b < batchSize_; ++b) {
            Require(cuQUb_.GetValue(b) <= cuQUb_.GetValue(b + 1U));
            Require(seqKUb_.GetValue(b) <= LI20FIX2_MAX_COMPRESSED_GROUPS);
            Require(residualUb_.GetValue(b) < 4U);
        }
        Require(coreUb_.GetValue(LI20C_SMALL_TASK_LO) <= coreUb_.GetValue(LI20C_SMALL_TASK_HI));
        Require(coreUb_.GetValue(LI20C_SMALL_TASK_HI) <= headerUb_.GetValue(LI20H_TOTAL_SMALL_TASKS));
        Require(coreUb_.GetValue(LI20C_MERGE_SMALL_LO) <= coreUb_.GetValue(LI20C_MERGE_SMALL_HI));
        Require(coreUb_.GetValue(LI20C_MERGE_SMALL_HI) <= headerUb_.GetValue(LI20H_QTILE_COUNT));
        Require(coreUb_.GetValue(LI20C_RESERVED) == 0U);

        uint32_t qCursor = 0;
        uint32_t smallTasks = 0;
        uint32_t smallCount = 0;
        uint32_t fullCount = 0;
        uint32_t fullOnThisCore = 0;
        for (uint32_t b = 0; b < batchSize_; ++b) {
            LiV2Batch batch = LoadBatch(b);
            const uint32_t qLen = cuQUb_.GetValue(b + 1U) - cuQUb_.GetValue(b);
            Require(batch.word[LI20B_QLEN] == qLen);
            Require(batch.word[LI20B_SEQUSED_K] == seqKUb_.GetValue(b));
            Require(batch.word[LI20B_RESIDUAL] == residualUb_.GetValue(b));
            Require(batch.word[LI20B_ORIGINAL_L] == seqKUb_.GetValue(b) * 4U + residualUb_.GetValue(b));
            Require(batch.word[LI20B_ORIGINAL_L] <= 65537U);
            Require(batch.word[LI20B_GLOBAL_ROW_BEGIN] == cuQUb_.GetValue(b));
            Require(batch.word[LI20B_QTILE_BEGIN] == qCursor);
            const uint32_t tileCount = headerUb_.GetValue(LI20H_QTILE_COUNT);
            Require(qCursor <= tileCount && batch.word[LI20B_QTILE_COUNT] <= tileCount - qCursor);
            Require(batch.word[LI20B_FLAGS] == 0U);
            if (qLen == 0U) {
                Require(batch.word[LI20B_QTILE_COUNT] == 0U);
            }
            for (uint32_t j = 0; j < batch.word[LI20B_QTILE_COUNT]; ++j) {
                LiV2QTile tile = LoadQTile(qCursor + j);
                Require(Li20Fix2QBatch(tile.word0) == b);
                Require(Li20Fix2QReservedZero(tile.word1));
                const uint32_t rows = Li20Fix2QQRows(tile.word0);
                const bool full = Li20Fix2QFull(tile.word0);
                const uint32_t tasks = Li20Fix2QTaskCount(tile.word0);
                Require(rows != 0U && rows <= (full ? LI20FIX2_FULL_S1 : LI20FIX2_SMALL_S1));
                Require(Li20Fix2QQStart(tile.word0) + rows <= qLen);
                Require(tasks <= 32U && tasks == (MaxTileGroups(batch, tile) + 511U) / 512U);
                Require(Li20Fix2QFirstCore(tile.word1) < coreNum_);
                Require(Li20Fix2QLastCore(tile.word1) < coreNum_);
                if (full) {
                    ++fullCount;
                    Require(Li20Fix2QDirect(tile.word1));
                    Require(!Li20Fix2QPartialEligible(tile.word1));
                    Require(Li20Fix2QFirstCore(tile.word1) == Li20Fix2QLastCore(tile.word1));
                    if (Li20Fix2QFirstCore(tile.word1) == coreId_) {
                        ++fullOnThisCore;
                    }
                } else {
                    ++smallCount;
                    smallTasks += tasks;
                    Require(Li20Fix2QDirect(tile.word1) == (tasks == 1U));
                    hasPartialTiles_ = hasPartialTiles_ || tasks > 1U;
                    Require(Li20Fix2QFirstCore(tile.word1) <= Li20Fix2QLastCore(tile.word1));
                }
            }
            qCursor += batch.word[LI20B_QTILE_COUNT];
        }
        Require(qCursor == headerUb_.GetValue(LI20H_QTILE_COUNT));
        Require(smallTasks == headerUb_.GetValue(LI20H_TOTAL_SMALL_TASKS));
        Require(smallCount == headerUb_.GetValue(LI20H_SMALL_QCOUNT));
        Require(fullCount == headerUb_.GetValue(LI20H_FULL_QCOUNT));
        Require(fullOnThisCore == coreUb_.GetValue(LI20C_FULL_QCOUNT));
    }

    __aicore__ inline LocalTensor<float> RunningValues(uint32_t row)
    {
        return arena_[ARENA_RUNNING_OFFSET + row * COMPACT_BYTES].template ReinterpretCast<float>();
    }

    __aicore__ inline LocalTensor<int32_t> RunningIndices(uint32_t row)
    {
        return arena_[ARENA_RUNNING_OFFSET + row * COMPACT_BYTES + TOPK_ITEMS * sizeof(float)]
            .template ReinterpretCast<int32_t>();
    }

    __aicore__ inline LocalTensor<float> ScoreValues(uint32_t row)
    {
        return arena_[ARENA_SCORE_OFFSET + row * TOPK_ITEMS * sizeof(float)].template ReinterpretCast<float>();
    }

    __aicore__ inline void LoadPageTable(uint32_t batchId)
    {
        CopyI32WithTail(pageTableUb_, blockTableGm_[static_cast<uint64_t>(batchId) * maxBlockNumPerBatch_],
                        maxBlockNumPerBatch_, 128U);
    }

    __aicore__ inline void ConsumeScoreRow(const LiV2QTile& tile, const LiV2Batch& batch,
                                           uint32_t half, uint32_t row, uint32_t cubeIndex,
                                           uint32_t groupStart, uint32_t validGroups, uint32_t qRows,
                                           uint32_t scratchOffset)
    {
        // D-30 fix 2: the per-head scratch must not alias the small-path row
        // cache (row3 slot0 lives at STREAM_VALUES_OFFSET). The full path passes
        // STREAM_VALUES_OFFSET (no cache in use); the small path passes
        // SMALL_MERGE_OFFSET, which is unused until the post-cube merge.
        const uint32_t localRow = row;
        const uint32_t globalQRow = Li20Fix2QQStart(tile.word0) + half * 16U + row;
        const uint32_t globalRow = batch.word[LI20B_GLOBAL_ROW_BEGIN] + globalQRow;
        CopyWeights32B(weightUb_, weightsGm_[static_cast<uint64_t>(globalRow) * 4U]);
        LocalTensor<float> cUb = arena_[ARENA_C_OFFSET].template ReinterpretCast<float>();
        LocalTensor<float> score = ScoreValues(localRow);
        LocalTensor<float> h0 = arena_[scratchOffset].template ReinterpretCast<float>();
        LocalTensor<float> h1 = arena_[scratchOffset + 32U * sizeof(float)].template ReinterpretCast<float>();
        LocalTensor<float> h2 = arena_[scratchOffset + 64U * sizeof(float)].template ReinterpretCast<float>();
        LocalTensor<float> h3 = arena_[scratchOffset + 96U * sizeof(float)].template ReinterpretCast<float>();
        LocalTensor<float> sum01 = arena_[scratchOffset + 128U * sizeof(float)].template ReinterpretCast<float>();
        LocalTensor<float> sum23 = arena_[scratchOffset + 160U * sizeof(float)].template ReinterpretCast<float>();
        // 310P GetTensorC<UB, NZ> layout for [M=qRows*4, N=128] is N-major:
        //   offset = (nBlock * ceil(M/16) + m/16) * 256 + (m % 16) * 16 + j
        // (16x16 fp32 fractal, 256 floats per N-block row-fractal), NOT the
        // arch22 nBlock*2048 + m*16 row-major assumption.
        const uint32_t mBlocks = (qRows + 3U) / 4U;
        const uint32_t rowBlock = localRow >> 2U;
        const uint32_t rowInside = (localRow & 3U) * 64U;   // ((localRow%4)*4 + head)*16 = %4*64 + head*16
        for (uint32_t nBlock = 0; nBlock < 8U; ++nBlock) {
            const uint32_t n0 = nBlock * 16U;
            if (n0 >= validGroups) {
                break;
            }
            const uint32_t valid = validGroups - n0 < 16U ? validGroups - n0 : 16U;
            const uint32_t cBase = (nBlock * mBlocks + rowBlock) * 256U + rowInside;
            Muls(h0, cUb[cBase + 0U * 16U], weightUb_.GetValue(0), 16U);
            Muls(h1, cUb[cBase + 1U * 16U], weightUb_.GetValue(1), 16U);
            Muls(h2, cUb[cBase + 2U * 16U], weightUb_.GetValue(2), 16U);
            Muls(h3, cUb[cBase + 3U * 16U], weightUb_.GetValue(3), 16U);
            PipeBarrier<PIPE_V>();
            Add(sum01, h0, h1, 16U);
            Add(sum23, h2, h3, 16U);
            PipeBarrier<PIPE_V>();
            Add(sum01, sum01, sum23, 16U);
            PipeBarrier<PIPE_V>();
            Adds(score[cubeIndex * 128U + n0], sum01, 0.0f, valid);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PrepareCurrentIndices(const LocalTensor<int32_t>& current,
                                                 uint32_t visibleGroups, uint32_t taskId)
    {
        Duplicate(current, -1, TOPK_ITEMS);
        PipeBarrier<PIPE_V>();
        for (uint32_t cube = 0; cube < 4U; ++cube) {
            const uint32_t groupStart = taskId * 512U + cube * 128U;
            if (groupStart >= visibleGroups) {
                break;
            }
            const uint32_t validCube = visibleGroups - groupStart < 128U ? visibleGroups - groupStart : 128U;
            for (uint32_t nBlock = 0; nBlock < 8U; ++nBlock) {
                const uint32_t n0 = nBlock * 16U;
                if (n0 >= validCube) {
                    break;
                }
                const uint32_t valid = validCube - n0 < 16U ? validCube - n0 : 16U;
                Adds(current[cube * 128U + n0], globalIndices_, static_cast<int32_t>(groupStart + n0), valid);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WriteInvalidRow(uint32_t globalRow)
    {
        LocalTensor<int32_t> invalid = globalIndices_;
        Duplicate(invalid, -1, TOPK_ITEMS);
        PipeBarrier<PIPE_ALL>();
        WriteIndices512(outputGm_[static_cast<uint64_t>(globalRow) * TOPK_ITEMS], invalid);
        ArithProgression<int32_t>(globalIndices_, 0, 1, TOPK_ITEMS);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WriteDirectRow(uint32_t globalRow, uint32_t localRow)
    {
        WriteIndices512(outputGm_[static_cast<uint64_t>(globalRow) * TOPK_ITEMS], RunningIndices(localRow));
    }

    __aicore__ inline void WritePartialRow(uint32_t qTile, uint32_t core, uint32_t localRow)
    {
        const uint64_t offset = (static_cast<uint64_t>(qTile) * coreNum_ + core) * 4U * TOPK_ITEMS +
                                static_cast<uint64_t>(localRow) * TOPK_ITEMS;
        WriteValues512(partialValuesGm_[offset], RunningValues(localRow));
        WriteIndices512(partialIndicesGm_[offset], RunningIndices(localRow));
    }

    __aicore__ inline void ProcessFullHalf(const LiV2QTile& tile, const LiV2Batch& batch,
                                           uint32_t half, uint32_t rows, uint32_t taskCount)
    {
        if (taskCount == 0U) {
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t globalRow = batch.word[LI20B_GLOBAL_ROW_BEGIN] +
                                           Li20Fix2QQStart(tile.word0) + half * 16U + row;
                WriteInvalidRow(globalRow);
            }
            return;
        }
        const uint32_t globalRowStart = batch.word[LI20B_GLOBAL_ROW_BEGIN] + Li20Fix2QQStart(tile.word0) + half * 16U;
        cube_.StageQuery(globalRowStart, rows);
        for (uint32_t row = 0; row < rows; ++row) {
            InitCompactTopK(RunningValues(row), RunningIndices(row));
        }
        const uint32_t maxGroups = MaxTileGroups(batch, tile);
        for (uint32_t task = 0; task < taskCount; ++task) {
            for (uint32_t row = 0; row < rows; ++row) {
                Duplicate(ScoreValues(row).template ReinterpretCast<int32_t>(), NEG_INF_BITS, TOPK_ITEMS);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t cube = 0; cube < 4U; ++cube) {
                const uint32_t groupStart = task * 512U + cube * 128U;
                if (groupStart >= maxGroups) {
                    break;
                }
                const uint32_t validCube = maxGroups - groupStart < 128U ? maxGroups - groupStart : 128U;
                LocalTensor<float> cUb = arena_[ARENA_C_OFFSET].template ReinterpretCast<float>();
                cube_.ComputeCube(pageTableUb_, groupStart, validCube, cUb);
                for (uint32_t row = 0; row < rows; ++row) {
                    const uint32_t visible = VisibleGroups(batch, Li20Fix2QQStart(tile.word0), half * 16U + row);
                    if (groupStart < visible) {
                        const uint32_t validRow = visible - groupStart < 128U ? visible - groupStart : 128U;
                        ConsumeScoreRow(tile, batch, half, row, cube, groupStart, validRow, rows,
                                        STREAM_VALUES_OFFSET);
                    }
                }
            }
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t visible = VisibleGroups(batch, Li20Fix2QQStart(tile.word0), half * 16U + row);
                LocalTensor<int32_t> current = arena_[FULL_MERGE_OFFSET].template ReinterpretCast<int32_t>();
                PrepareCurrentIndices(current, visible, task);
                ProcessFullTopKRow(arena_, ScoreValues(row), current, RunningValues(row), RunningIndices(row),
                                   task >= 2U);
            }
        }
        // D-30 fix: no per-half mm.End(); one End per core happens in Process().
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t globalRow = globalRowStart + row;
            WriteDirectRow(globalRow, row);
        }
    }

    __aicore__ inline void ProcessFullTiles()
    {
        const uint32_t qTiles = headerUb_.GetValue(LI20H_QTILE_COUNT);
        uint32_t loadedBatch = UINT32_MAX;
        for (uint32_t q = 0; q < qTiles; ++q) {
            LiV2QTile tile = LoadQTile(q);
            if (!Li20Fix2QFull(tile.word0) || Li20Fix2QFirstCore(tile.word1) != coreId_) {
                continue;
            }
            const uint32_t batchId = Li20Fix2QBatch(tile.word0);
            LiV2Batch batch = LoadBatch(batchId);
            if (loadedBatch != batchId) {
                LoadPageTable(batchId);
                loadedBatch = batchId;
            }
            const uint32_t rows = Li20Fix2QQRows(tile.word0);
            const uint32_t tasks = Li20Fix2QTaskCount(tile.word0);
            for (uint32_t half = 0; half < 2U; ++half) {
                if (half * 16U >= rows) {
                    break;
                }
                const uint32_t halfRows = rows - half * 16U < 16U ? rows - half * 16U : 16U;
                ProcessFullHalf(tile, batch, half, halfRows, tasks);
            }
        }
    }

    __aicore__ inline LiV2QTile LocateSmallTask(uint32_t taskId, uint32_t& firstTask)
    {
        const uint32_t qTiles = headerUb_.GetValue(LI20H_QTILE_COUNT);
        while (smallCursorQ_ < qTiles) {
            LiV2QTile tile = LoadQTile(smallCursorQ_);
            if (Li20Fix2QFull(tile.word0)) {
                ++smallCursorQ_;
                continue;
            }
            const uint32_t tasks = Li20Fix2QTaskCount(tile.word0);
            if (taskId < smallCursorPrefix_ + tasks) {
                firstTask = smallCursorPrefix_;
                return tile;
            }
            smallCursorPrefix_ += tasks;
            ++smallCursorQ_;
        }
        LiV2Fatal();
        return {};
    }

    __aicore__ inline void ProcessSmallSegment(const LiV2QTile& tile, const LiV2Batch& batch,
                                               uint32_t firstTask, uint32_t taskLo, uint32_t taskHi)
    {
        const uint32_t qTileIndex = smallCursorQ_;
        const uint32_t rows = Li20Fix2QQRows(tile.word0);
        const uint32_t globalRowStart = batch.word[LI20B_GLOBAL_ROW_BEGIN] + Li20Fix2QQStart(tile.word0);
        LoadPageTable(Li20Fix2QBatch(tile.word0));
        cube_.StageQuery(globalRowStart, rows);
        uint32_t cacheCount[LI20FIX2_SMALL_S1] = {0U, 0U, 0U, 0U};
        for (uint32_t row = 0; row < rows; ++row) {
            InitCompactTopK(RunningValues(row), RunningIndices(row));
        }
        const uint32_t maxGroups = MaxTileGroups(batch, tile);
        for (uint32_t taskId = taskLo; taskId < taskHi; ++taskId) {
            const uint32_t task = taskId - firstTask;
            for (uint32_t row = 0; row < rows; ++row) {
                Duplicate(ScoreValues(row).template ReinterpretCast<int32_t>(), NEG_INF_BITS, TOPK_ITEMS);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t cube = 0; cube < 4U; ++cube) {
                const uint32_t groupStart = task * 512U + cube * 128U;
                if (groupStart >= maxGroups) {
                    break;
                }
                const uint32_t validCube = maxGroups - groupStart < 128U ? maxGroups - groupStart : 128U;
                LocalTensor<float> cUb = arena_[ARENA_C_OFFSET].template ReinterpretCast<float>();
                cube_.ComputeCube(pageTableUb_, groupStart, validCube, cUb);
                for (uint32_t row = 0; row < rows; ++row) {
                    const uint32_t visible = VisibleGroups(batch, Li20Fix2QQStart(tile.word0), row);
                    if (groupStart < visible) {
                        const uint32_t validRow = visible - groupStart < 128U ? visible - groupStart : 128U;
                        ConsumeScoreRow(tile, batch, 0U, row, cube, groupStart, validRow, rows,
                                        SMALL_MERGE_OFFSET);
                    }
                }
            }
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t visible = VisibleGroups(batch, Li20Fix2QQStart(tile.word0), row);
                LocalTensor<int32_t> current = arena_[SMALL_MERGE_OFFSET].template ReinterpretCast<int32_t>();
                PrepareCurrentIndices(current, visible, task);
                LocalTensor<float> cache = arena_[ARENA_CACHE_OFFSET + row * 4U * COMPACT_BYTES]
                    .template ReinterpretCast<float>();
                const bool flush = cacheCount[row] == 3U || taskId + 1U == taskHi;
                ProcessCachedTopKRow(arena_, ScoreValues(row), current, cache, cacheCount[row], flush,
                                     RunningValues(row), RunningIndices(row));
                cacheCount[row] = flush ? 0U : cacheCount[row] + 1U;
            }
        }
        // D-30 fix: no per-segment mm.End(); one End per core happens in Process().
        const bool direct = Li20Fix2QDirect(tile.word1);
        for (uint32_t row = 0; row < rows; ++row) {
            if (direct) {
                WriteDirectRow(globalRowStart + row, row);
            } else {
                WritePartialRow(qTileIndex, coreId_, row);
            }
        }
    }

    __aicore__ inline void ProcessSmallTasks()
    {
        smallCursorQ_ = 0;
        smallCursorPrefix_ = 0;
        uint32_t taskId = coreUb_.GetValue(LI20C_SMALL_TASK_LO);
        const uint32_t taskHi = coreUb_.GetValue(LI20C_SMALL_TASK_HI);
        while (taskId < taskHi) {
            uint32_t firstTask = 0;
            LiV2QTile tile = LocateSmallTask(taskId, firstTask);
            const uint32_t segmentHi = taskHi < firstTask + Li20Fix2QTaskCount(tile.word0) ?
                                           taskHi : firstTask + Li20Fix2QTaskCount(tile.word0);
            LiV2Batch batch = LoadBatch(Li20Fix2QBatch(tile.word0));
            ProcessSmallSegment(tile, batch, firstTask, taskId, segmentHi);
            taskId = segmentHi;
        }
    }

    __aicore__ inline void ProcessLDRow(uint32_t qTileIndex, const LiV2QTile& tile,
                                        const LiV2Batch& batch, uint32_t row)
    {
        const uint32_t globalRow = batch.word[LI20B_GLOBAL_ROW_BEGIN] + Li20Fix2QQStart(tile.word0) + row;
        const uint32_t taskCount = Li20Fix2QTaskCount(tile.word0);
        if (taskCount == 0U) {
            WriteInvalidRow(globalRow);
            return;
        }
        const uint32_t firstCore = Li20Fix2QFirstCore(tile.word1);
        const uint32_t lastCore = Li20Fix2QLastCore(tile.word1);
        const uint32_t partCount = lastCore - firstCore + 1U;
        const uint32_t levelCount = (partCount + 3U) / 4U;
        LocalTensor<float> accumA = arena_[148U * 1024U].template ReinterpretCast<float>();
        LocalTensor<int32_t> accumAIndices = accumA[TOPK_ITEMS].template ReinterpretCast<int32_t>();
        LocalTensor<float> accumB = arena_[152U * 1024U].template ReinterpretCast<float>();
        LocalTensor<int32_t> accumBIndices = accumB[TOPK_ITEMS].template ReinterpretCast<int32_t>();
        for (uint32_t level = 0; level < levelCount; ++level) {
            const uint32_t groupStart = level * 4U;
            const uint32_t groupCount = partCount - groupStart < 4U ? partCount - groupStart : 4U;
            for (uint32_t j = 0; j < groupCount; ++j) {
                const uint32_t core = firstCore + groupStart + j;
                const uint64_t offset = (static_cast<uint64_t>(qTileIndex) * coreNum_ + core) * 4U * TOPK_ITEMS +
                                        static_cast<uint64_t>(row) * TOPK_ITEMS;
                LocalTensor<float> compact = arena_[j * COMPACT_BYTES].template ReinterpretCast<float>();
                LocalTensor<int32_t> compactIndices = compact[TOPK_ITEMS].template ReinterpretCast<int32_t>();
                DataCopy(compact, partialValuesGm_[offset], TOPK_ITEMS);
                DataCopy(compactIndices, partialIndicesGm_[offset], TOPK_ITEMS);
                PipeBarrier<PIPE_ALL>();
                LocalTensor<float> proposals = arena_[(16U + j * 16U) * 1024U].template ReinterpretCast<float>();
                LocalTensor<float> concatTmp = arena_[184U * 1024U].template ReinterpretCast<float>();
                CompactToProposals(compact, compactIndices, proposals, concatTmp);
            }
            LocalTensor<float> p0 = arena_[16U * 1024U].template ReinterpretCast<float>();
            LocalTensor<float> p1 = arena_[32U * 1024U].template ReinterpretCast<float>();
            LocalTensor<float> p2 = arena_[48U * 1024U].template ReinterpretCast<float>();
            LocalTensor<float> p3 = arena_[64U * 1024U].template ReinterpretCast<float>();
            LocalTensor<float> merged = arena_[80U * 1024U].template ReinterpretCast<float>();
            LocalTensor<float> groupValues = arena_[144U * 1024U].template ReinterpretCast<float>();
            LocalTensor<int32_t> groupIndices = groupValues[TOPK_ITEMS].template ReinterpretCast<int32_t>();
            ProcessDeterministicLD(p0, p1, p2, p3, groupCount, merged, groupValues, groupIndices);
            if (level == 0U) {
                VecCopyI32(accumA.template ReinterpretCast<int32_t>(), groupValues.template ReinterpretCast<int32_t>(),
                           CACHE_SLOT_FLOATS);
                continue;
            }
            LocalTensor<float> props0 = arena_[156U * 1024U].template ReinterpretCast<float>();
            LocalTensor<float> props1 = arena_[172U * 1024U].template ReinterpretCast<float>();
            LocalTensor<float> concatTmp = arena_[188U * 1024U].template ReinterpretCast<float>();
            if ((level & 1U) != 0U) {
                MergeCompactPair(accumA, accumAIndices, groupValues, groupIndices,
                                 accumB, accumBIndices, props0, props1, merged, concatTmp);
            } else {
                MergeCompactPair(accumB, accumBIndices, groupValues, groupIndices,
                                 accumA, accumAIndices, props0, props1, merged, concatTmp);
            }
        }
        LocalTensor<float> finalValues = (levelCount & 1U) != 0U ? accumA : accumB;
        LocalTensor<int32_t> finalIndices = (levelCount & 1U) != 0U ? accumAIndices : accumBIndices;
        WriteIndices512(outputGm_[static_cast<uint64_t>(globalRow) * TOPK_ITEMS], finalIndices);
    }

    __aicore__ inline void RunDeterministicLD()
    {
        const uint32_t mergeLo = coreUb_.GetValue(LI20C_MERGE_SMALL_LO);
        const uint32_t mergeHi = coreUb_.GetValue(LI20C_MERGE_SMALL_HI);
        for (uint32_t q = mergeLo; q < mergeHi; ++q) {
            LiV2QTile tile = LoadQTile(q);
            if (Li20Fix2QFull(tile.word0) || Li20Fix2QDirect(tile.word1)) {
                continue;
            }
            LiV2Batch batch = LoadBatch(Li20Fix2QBatch(tile.word0));
            const uint32_t rows = Li20Fix2QQRows(tile.word0);
            for (uint32_t row = 0; row < rows; ++row) {
                ProcessLDRow(q, tile, batch, row);
            }
        }
    }

private:
    TPipe* pipe_ = nullptr;
    uint32_t coreId_ = 0;
    uint32_t coreNum_ = 0;
    uint32_t batchSize_ = 0;
    uint32_t totalQuery_ = 0;
    uint32_t blockSize_ = 0;
    uint32_t maxBlockNumPerBatch_ = 0;
    uint32_t physicalBlockNum_ = 0;
    uint32_t smallCursorQ_ = 0;
    uint32_t smallCursorPrefix_ = 0;
    bool hasPartialTiles_ = false;
    LIV2TilingData* tiling_ = nullptr;

    GlobalTensor<half> queryGm_;
    GlobalTensor<half> keyGm_;
    GlobalTensor<float> weightsGm_;
    GlobalTensor<uint32_t> cuQGm_;
    GlobalTensor<uint32_t> seqKGm_;
    GlobalTensor<uint32_t> residualGm_;
    GlobalTensor<int32_t> blockTableGm_;
    GlobalTensor<uint32_t> metadataGm_;
    GlobalTensor<int32_t> outputGm_;
    GlobalTensor<float> partialValuesGm_;
    GlobalTensor<int32_t> partialIndicesGm_;
    GlobalTensor<int32_t> barrierGm_;

    TBuf<TPosition::VECIN> arenaBuf_;
    TBuf<TPosition::VECCALC> headerBuf_;
    TBuf<TPosition::VECCALC> coreBuf_;
    TBuf<TPosition::VECCALC> qTileBuf_;
    TBuf<TPosition::VECCALC> batchBuf_;
    TBuf<TPosition::VECCALC> cuQBuf_;
    TBuf<TPosition::VECCALC> seqKBuf_;
    TBuf<TPosition::VECCALC> residualBuf_;
    TBuf<TPosition::VECCALC> pageTableBuf_;
    TBuf<TPosition::VECCALC> weightBuf_;
    TBuf<TPosition::VECCALC> indexBuf_;
    TBuf<TPosition::VECCALC> syncBuf_;
    LocalTensor<uint8_t> arena_;
    LocalTensor<uint32_t> headerUb_;
    LocalTensor<uint32_t> coreUb_;
    LocalTensor<uint32_t> qTileUb_;
    LocalTensor<uint32_t> batchUb_;
    LocalTensor<uint32_t> cuQUb_;
    LocalTensor<uint32_t> seqKUb_;
    LocalTensor<uint32_t> residualUb_;
    LocalTensor<int32_t> pageTableUb_;
    LocalTensor<float> weightUb_;
    LocalTensor<int32_t> globalIndices_;
    LocalTensor<int32_t> syncUb_;
    LiV2Arch20Cube cube_;
};

} // namespace LIV2Arch20
#endif // LIGHTNING_INDEXER_V2_KERNEL_ARCH20_H
