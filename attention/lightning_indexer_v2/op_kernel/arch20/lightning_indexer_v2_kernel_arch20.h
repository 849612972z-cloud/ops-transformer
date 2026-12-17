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

// Stage-6 Round 5: UB schedule directory for DEVICE_GENERATED mode (4 KiB total,
// replacing the 8 KiB dead nd2nzTmpBuf_ removed from LiV2Arch20Cube in Round 5).
constexpr uint32_t SCHED_QTILE_OFFSET = 0U;  // [0, 512) words: 256 q-tiles x 2 words (2 KiB)
constexpr uint32_t SCHED_BATCH_OFFSET = SCHED_QTILE_OFFSET + LI20FIX2_MAX_QTILES * LI20FIX2_QTILE_WORDS;  // 512
constexpr uint32_t SCHED_CORE_OFFSET = SCHED_BATCH_OFFSET + LI20FIX2_MAX_BATCH * LI20FIX2_BATCH_WORDS;    // 768
constexpr uint32_t SCHED_DIR_WORDS = SCHED_CORE_OFFSET + 32U * LI20FIX2_CORE_WORDS;  // 1024 words (4 KiB)
constexpr uint32_t SCHED_DIR_BYTES = SCHED_DIR_WORDS * sizeof(uint32_t);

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
        scheduleMode_ = tiling->arch20Contract;
        if (metadata != nullptr) {
            metadataGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(metadata),
                                        Li20Fix2AlignedWords(coreNum_));
        }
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
        if (scheduleMode_ == LI20FIX2_SCHEDULE_DEVICE_GENERATED) {
            BuildDeviceSchedule();
        } else {
            Require(scheduleMode_ == LI20FIX2_SCHEDULE_FROM_GM);
            LoadAndValidateMetadata();
        }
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
        pipe_->InitBuffer(schedDirBuf_, SCHED_DIR_BYTES);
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
        schedDirUb_ = schedDirBuf_.Get<uint32_t>();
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
        if (scheduleMode_ == LI20FIX2_SCHEDULE_DEVICE_GENERATED) {
            LiV2QTile tile;
            tile.word0 = schedDirUb_.GetValue(index * LI20FIX2_QTILE_WORDS);
            tile.word1 = schedDirUb_.GetValue(index * LI20FIX2_QTILE_WORDS + 1U);
            return tile;
        }
        const uint32_t group = index / 4U;
        const uint32_t slot = index % 4U;
        // Stage-6 Round 4: cache the last fetched 4-tile (32B) metadata group.
        // qTileUb_ is written ONLY here and metadataGm_ is read-only during
        // kernel execution; CopyWords keeps the MTE2->S fence on a miss.
        if (group != qTileCacheGroup_) {
            const uint32_t wordOffset = Li20Fix2QTileOffset(coreNum_) + group * 4U * LI20FIX2_QTILE_WORDS;
            CopyWords(qTileUb_, metadataGm_[wordOffset], 4U * LI20FIX2_QTILE_WORDS);
            qTileCacheGroup_ = group;
        }
        LiV2QTile tile;
        tile.word0 = qTileUb_.GetValue(slot * 2U);
        tile.word1 = qTileUb_.GetValue(slot * 2U + 1U);
        return tile;
    }

    __aicore__ inline LiV2Batch LoadBatch(uint32_t index)
    {
        LiV2Batch batch;
        if (scheduleMode_ == LI20FIX2_SCHEDULE_DEVICE_GENERATED) {
            const uint32_t base = SCHED_BATCH_OFFSET + index * LI20FIX2_BATCH_WORDS;
            for (uint32_t i = 0; i < LI20FIX2_BATCH_WORDS; ++i) {
                batch.word[i] = schedDirUb_.GetValue(base + i);
            }
            return batch;
        }
        const uint32_t wordOffset = Li20Fix2BatchOffset(coreNum_) + index * LI20FIX2_BATCH_WORDS;
        CopyWords(batchUb_, metadataGm_[wordOffset], LI20FIX2_BATCH_WORDS);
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

    // Stage-6 Round 5: build the identical fixed-topology schedule in UB from
    // already-loaded cu_q / seqused_k / cmp_residual_k when metadata == nullptr.
    // Every core runs the same deterministic monotonic O(qTileCount) algorithm
    // (zero GM metadata writes, zero SyncAll, zero cross-core traffic), with all
    // P0/D-51 value validations enforced on device via Require -> trap() (507016).
    __aicore__ inline uint32_t SchedQWord0(uint32_t q) const
    {
        return schedDirUb_.GetValue(q * LI20FIX2_QTILE_WORDS);
    }

    __aicore__ inline uint32_t SchedQWord1(uint32_t q) const
    {
        return schedDirUb_.GetValue(q * LI20FIX2_QTILE_WORDS + 1U);
    }

    __aicore__ inline void SchedSetQ(uint32_t q, uint32_t w0, uint32_t w1)
    {
        schedDirUb_.SetValue(q * LI20FIX2_QTILE_WORDS, w0);
        schedDirUb_.SetValue(q * LI20FIX2_QTILE_WORDS + 1U, w1);
    }

    __aicore__ inline uint32_t SchedCoreGet(uint32_t c, uint32_t field) const
    {
        return schedDirUb_.GetValue(SCHED_CORE_OFFSET + c * LI20FIX2_CORE_WORDS + field);
    }

    __aicore__ inline void SchedCoreSet(uint32_t c, uint32_t field, uint32_t value)
    {
        schedDirUb_.SetValue(SCHED_CORE_OFFSET + c * LI20FIX2_CORE_WORDS + field, value);
    }

    __aicore__ inline void PlaceFullTilesDevice(uint32_t qCursor)
    {
        for (uint32_t q = 0; q < qCursor; ++q) {
            const uint32_t w0 = SchedQWord0(q);
            if (!Li20Fix2QFull(w0)) {
                continue;
            }
            const uint32_t rows = Li20Fix2QQRows(w0);
            const uint32_t tasks = Li20Fix2QTaskCount(w0);
            const uint32_t cost = tasks * 4U * ((rows + 15U) / 16U);
            uint32_t selected = 0U;
            uint32_t selectedLoad = SchedCoreGet(0U, LI20C_FULL_COST) + SchedCoreGet(0U, LI20C_SMALL_COST);
            for (uint32_t c = 1U; c < coreNum_; ++c) {
                const uint32_t load = SchedCoreGet(c, LI20C_FULL_COST) + SchedCoreGet(c, LI20C_SMALL_COST);
                if (load < selectedLoad) {
                    selected = c;
                    selectedLoad = load;
                }
            }
            SchedSetQ(q, w0, Li20Fix2PackQTileWord1(selected, selected, true, false));
            SchedCoreSet(selected, LI20C_FULL_QCOUNT, SchedCoreGet(selected, LI20C_FULL_QCOUNT) + 1U);
            SchedCoreSet(selected, LI20C_FULL_COST, SchedCoreGet(selected, LI20C_FULL_COST) + cost);
        }
    }

    __aicore__ inline void BuildDeviceSchedule()
    {
        Require(coreId_ < coreNum_ && coreNum_ >= 1U && coreNum_ <= 32U);
        Require(batchSize_ >= 1U && batchSize_ <= LI20FIX2_MAX_BATCH);
        Require(totalQuery_ >= 1U && totalQuery_ <= LI20FIX2_MAX_QUERY_TOKENS);
        CopyU32WithTail(cuQUb_, cuQGm_, batchSize_ + 1U, 128U);
        CopyU32WithTail(seqKUb_, seqKGm_, batchSize_, 128U);
        CopyU32WithTail(residualUb_, residualGm_, batchSize_, 128U);
        Require(cuQUb_.GetValue(0) == 0U);

        uint32_t qCursor = 0U;
        uint32_t smallQCount = 0U;
        uint32_t fullQCount = 0U;
        uint32_t totalSmallTasks = 0U;
        uint32_t nSmall = 0U;

        for (uint32_t b = 0; b < batchSize_; ++b) {
            const uint32_t qBegin = cuQUb_.GetValue(b);
            const uint32_t qEnd = cuQUb_.GetValue(b + 1U);
            Require(qBegin <= qEnd);
            const uint32_t seqK = seqKUb_.GetValue(b);
            const uint32_t residual = residualUb_.GetValue(b);
            Require(seqK <= LI20FIX2_MAX_COMPRESSED_GROUPS);
            Require(residual < 4U);
            const uint32_t originalL = seqK * 4U + residual;
            Require(originalL <= 65537U);

            const uint32_t qLen = qEnd - qBegin;
            const bool fullClass = qLen > LI20FIX2_SMALL_S1;
            const uint32_t tileSize = fullClass ? LI20FIX2_FULL_S1 : LI20FIX2_SMALL_S1;
            const uint32_t batchQTileCount = qLen == 0U ? 0U : (qLen + tileSize - 1U) / tileSize;
            Require(qCursor <= LI20FIX2_MAX_QTILES && batchQTileCount <= LI20FIX2_MAX_QTILES - qCursor);

            const uint32_t bBase = SCHED_BATCH_OFFSET + b * LI20FIX2_BATCH_WORDS;
            schedDirUb_.SetValue(bBase + LI20B_QLEN, qLen);
            schedDirUb_.SetValue(bBase + LI20B_SEQUSED_K, seqK);
            schedDirUb_.SetValue(bBase + LI20B_RESIDUAL, residual);
            schedDirUb_.SetValue(bBase + LI20B_ORIGINAL_L, originalL);
            schedDirUb_.SetValue(bBase + LI20B_GLOBAL_ROW_BEGIN, qBegin);
            schedDirUb_.SetValue(bBase + LI20B_QTILE_BEGIN, qCursor);
            schedDirUb_.SetValue(bBase + LI20B_QTILE_COUNT, batchQTileCount);
            schedDirUb_.SetValue(bBase + LI20B_FLAGS, 0U);

            LiV2Batch batch;
            for (uint32_t i = 0; i < LI20FIX2_BATCH_WORDS; ++i) {
                batch.word[i] = schedDirUb_.GetValue(bBase + i);
            }
            for (uint32_t j = 0; j < batchQTileCount; ++j) {
                const uint32_t qStart = j * tileSize;
                const uint32_t rows = (qLen - qStart) < tileSize ? (qLen - qStart) : tileSize;
                const uint32_t maxVisible = VisibleGroups(batch, qStart, rows - 1U);
                const uint32_t taskCount = (maxVisible + LI20FIX2_S2_TASK - 1U) / LI20FIX2_S2_TASK;
                SchedSetQ(qCursor + j, Li20Fix2PackQTileWord0(b, qStart, rows, fullClass, taskCount, 0U), 0U);
                if (fullClass) {
                    ++fullQCount;
                } else {
                    ++smallQCount;
                    ++nSmall;
                    totalSmallTasks += taskCount;
                }
            }
            qCursor += batchQTileCount;
        }
        const uint32_t totalQuery = cuQUb_.GetValue(batchSize_);
        Require(totalQuery >= 1U && totalQuery <= totalQuery_);

        for (uint32_t c = 0; c < coreNum_; ++c) {
            for (uint32_t f = 0; f < LI20FIX2_CORE_WORDS; ++f) {
                SchedCoreSet(c, f, 0U);
            }
        }

        const bool queryParallelDirect = (totalQuery >= coreNum_) || (qCursor >= coreNum_);
        if (queryParallelDirect) {
            // Monotonic contiguous whole-tile partition near cumulative task share.
            uint32_t qScan = 0U;
            uint32_t cursor = 0U;
            uint32_t taskCursor = 0U;
            for (uint32_t core = 0; core < coreNum_; ++core) {
                const uint32_t lo = taskCursor;
                const uint32_t remTiles = nSmall - cursor;
                const uint32_t remCores = coreNum_ - core;
                if (remTiles != 0U) {
                    const uint32_t target = static_cast<uint32_t>(
                        (static_cast<uint64_t>(totalSmallTasks) * (core + 1U)) / coreNum_);
                    const uint32_t maxTake = remTiles < remCores ? 1U : (remTiles - remCores + 1U);
                    const uint32_t minTake = remCores == 1U ? remTiles : (remTiles >= remCores ? 1U : 0U);
                    uint32_t taken = 0U;
                    uint32_t sum = 0U;
                    while (taken < maxTake) {
                        while (qScan < qCursor && Li20Fix2QFull(SchedQWord0(qScan))) {
                            ++qScan;
                        }
                        Require(qScan < qCursor);
                        const uint32_t t = Li20Fix2QTaskCount(SchedQWord0(qScan));
                        if (taken >= minTake) {
                            const uint32_t current = taskCursor + sum;
                            const uint32_t next = current + t;
                            const uint32_t beforeDist = target > current ? target - current : current - target;
                            const uint32_t afterDist = target > next ? target - next : next - target;
                            if (afterDist >= beforeDist) {
                                break;
                            }
                        }
                        sum += t;
                        ++taken;
                        ++qScan;
                    }
                    cursor += taken;
                    taskCursor += sum;
                }
                SchedCoreSet(core, LI20C_SMALL_TASK_LO, lo);
                SchedCoreSet(core, LI20C_SMALL_TASK_HI, taskCursor);
                SchedCoreSet(core, LI20C_SMALL_COST, (taskCursor - lo) * 4U);
            }
            PlaceFullTilesDevice(qCursor);
            uint32_t core = 0U;
            uint32_t firstTask = 0U;
            for (uint32_t q = 0; q < qCursor; ++q) {
                const uint32_t w0 = SchedQWord0(q);
                if (Li20Fix2QFull(w0)) {
                    continue;
                }
                const uint32_t tasks = Li20Fix2QTaskCount(w0);
                if (tasks != 0U) {
                    while (core + 1U < coreNum_ && firstTask >= SchedCoreGet(core, LI20C_SMALL_TASK_HI)) {
                        ++core;
                    }
                    Require(firstTask >= SchedCoreGet(core, LI20C_SMALL_TASK_LO) &&
                            firstTask + tasks <= SchedCoreGet(core, LI20C_SMALL_TASK_HI));
                    SchedSetQ(q, w0, Li20Fix2PackQTileWord1(core, core, true, false));
                } else {
                    SchedSetQ(q, w0, Li20Fix2PackQTileWord1(0U, 0U, false, false));
                }
                firstTask += tasks;
            }
            hasPartialTiles_ = false;
        } else {
            // Fewer than coreNum query rows AND q-tiles: retain 8-core KV-split partials.
            for (uint32_t core = 0; core < coreNum_; ++core) {
                const uint32_t base = totalSmallTasks / coreNum_;
                const uint32_t rem = totalSmallTasks % coreNum_;
                const uint32_t lo = core * base + (core < rem ? core : rem);
                const uint32_t hi = lo + base + (core < rem ? 1U : 0U);
                SchedCoreSet(core, LI20C_SMALL_TASK_LO, lo);
                SchedCoreSet(core, LI20C_SMALL_TASK_HI, hi);
                SchedCoreSet(core, LI20C_SMALL_COST, (hi - lo) * 4U);
            }
            PlaceFullTilesDevice(qCursor);
            hasPartialTiles_ = false;
            uint32_t firstTask = 0U;
            for (uint32_t q = 0; q < qCursor; ++q) {
                const uint32_t w0 = SchedQWord0(q);
                if (Li20Fix2QFull(w0)) {
                    continue;
                }
                const uint32_t tasks = Li20Fix2QTaskCount(w0);
                uint32_t firstCore = 0U;
                uint32_t lastCore = 0U;
                if (tasks != 0U) {
                    bool foundFirst = false;
                    for (uint32_t c = 0; c < coreNum_; ++c) {
                        const uint32_t lo = SchedCoreGet(c, LI20C_SMALL_TASK_LO);
                        const uint32_t hi = SchedCoreGet(c, LI20C_SMALL_TASK_HI);
                        if (!foundFirst && firstTask >= lo && firstTask < hi) {
                            firstCore = c;
                            foundFirst = true;
                        }
                        if (firstTask + tasks - 1U >= lo && firstTask + tasks - 1U < hi) {
                            lastCore = c;
                        }
                    }
                    Require(foundFirst && firstCore <= lastCore);
                }
                const bool direct = (tasks == 1U);
                const bool partial = (tasks > 1U);
                hasPartialTiles_ = hasPartialTiles_ || partial;
                SchedSetQ(q, w0, Li20Fix2PackQTileWord1(firstCore, lastCore, direct, partial));
                firstTask += tasks;
            }
        }

        // Merge ranges over non-full, non-direct q-tiles (includes 0-task dummy tiles).
        uint32_t mergeCount = 0U;
        for (uint32_t q = 0; q < qCursor; ++q) {
            if (!Li20Fix2QFull(SchedQWord0(q)) && !Li20Fix2QDirect(SchedQWord1(q))) {
                ++mergeCount;
            }
        }
        for (uint32_t c = 0; c < coreNum_; ++c) {
            SchedCoreSet(c, LI20C_MERGE_SMALL_LO, 0U);
            SchedCoreSet(c, LI20C_MERGE_SMALL_HI, 0U);
        }
        const uint32_t mBase = mergeCount / coreNum_;
        const uint32_t mRem = mergeCount % coreNum_;
        uint32_t core = 0U;
        uint32_t rangeLo = 0U;
        uint32_t rangeHi = mBase + (mRem > 0U ? 1U : 0U);
        uint32_t mergeIdx = 0U;
        for (uint32_t q = 0; q < qCursor; ++q) {
            if (Li20Fix2QFull(SchedQWord0(q)) || Li20Fix2QDirect(SchedQWord1(q))) {
                continue;
            }
            while (core < coreNum_ && mergeIdx >= rangeHi) {
                ++core;
                rangeLo = rangeHi;
                rangeHi = rangeLo + mBase + (core < mRem ? 1U : 0U);
            }
            if (core < coreNum_ && mergeIdx == rangeLo) {
                SchedCoreSet(core, LI20C_MERGE_SMALL_LO, q);
            }
            if (core < coreNum_ && mergeIdx + 1U == rangeHi) {
                SchedCoreSet(core, LI20C_MERGE_SMALL_HI, q + 1U);
            }
            ++mergeIdx;
        }
        Require(mergeIdx == mergeCount);

        // Publish header + this core's record in the exact v2 ABI layout.
        for (uint32_t i = 0; i < LI20FIX2_HEADER_WORDS; ++i) {
            headerUb_.SetValue(i, 0U);
        }
        headerUb_.SetValue(LI20H_MAGIC, LI20FIX2_MAGIC);
        headerUb_.SetValue(LI20H_ABI_VERSION, LI20FIX2_ABI_VERSION);
        headerUb_.SetValue(LI20H_HEADER_WORDS, LI20FIX2_HEADER_WORDS);
        headerUb_.SetValue(LI20H_ALIGNED_WORDS, Li20Fix2AlignedWords(coreNum_));
        headerUb_.SetValue(LI20H_NPU_ARCH, LI20FIX2_NPU_ARCH);
        headerUb_.SetValue(LI20H_CORE_NUM, coreNum_);
        headerUb_.SetValue(LI20H_BATCH_SIZE, batchSize_);
        headerUb_.SetValue(LI20H_TOTAL_QUERY, totalQuery);
        headerUb_.SetValue(LI20H_QTILE_COUNT, qCursor);
        headerUb_.SetValue(LI20H_SMALL_QCOUNT, smallQCount);
        headerUb_.SetValue(LI20H_FULL_QCOUNT, fullQCount);
        headerUb_.SetValue(LI20H_TOTAL_SMALL_TASKS, totalSmallTasks);
        headerUb_.SetValue(LI20H_CORE_OFFSET, Li20Fix2CoreOffset());
        headerUb_.SetValue(LI20H_BATCH_OFFSET, Li20Fix2BatchOffset(coreNum_));
        headerUb_.SetValue(LI20H_QTILE_OFFSET, Li20Fix2QTileOffset(coreNum_));
        headerUb_.SetValue(LI20H_QTILE_CAPACITY, LI20FIX2_MAX_QTILES);
        headerUb_.SetValue(LI20H_BATCH_CAPACITY, LI20FIX2_MAX_BATCH);
        headerUb_.SetValue(LI20H_SMALL_S1, LI20FIX2_SMALL_S1);
        headerUb_.SetValue(LI20H_FULL_S1, LI20FIX2_FULL_S1);
        headerUb_.SetValue(LI20H_S2_TASK, LI20FIX2_S2_TASK);
        headerUb_.SetValue(LI20H_CUBE_N, LI20FIX2_CUBE_N);
        headerUb_.SetValue(LI20H_TOPK, LI20FIX2_TOPK);
        headerUb_.SetValue(LI20H_RETURN_VALUE, 0U);
        headerUb_.SetValue(LI20H_LAYOUT_ATTR, LI20FIX2_LAYOUT_ATTR);
        headerUb_.SetValue(LI20H_FLAGS, LI20FIX2_FLAGS);
        headerUb_.SetValue(LI20H_SCHEDULE_HASH, ComputeScheduleHashUb());
        headerUb_.SetValue(LI20H_PARTIAL_CORE_STRIDE, LI20FIX2_PARTIAL_CORE_STRIDE_BYTES);
        headerUb_.SetValue(LI20H_PARTIAL_QTILE_STRIDE, Li20Fix2PartialQTileStrideBytes(coreNum_));
        headerUb_.SetValue(LI20H_PARTIAL_WORKSPACE_BYTES, Li20Fix2PartialWorkspaceBytes(coreNum_));
        headerUb_.SetValue(LI20H_BARRIER_WORDS, Li20Fix2BarrierWords(coreNum_));
        headerUb_.SetValue(LI20H_MATMUL_TILING_ID, LI20FIX2_MATMUL_TILING_ID);
        headerUb_.SetValue(LI20H_SOURCE_TASK_TYPE, LI20FIX2_SOURCE_EXPLICIT_CUBE);
        for (uint32_t f = 0; f < LI20FIX2_CORE_WORDS; ++f) {
            coreUb_.SetValue(f, SchedCoreGet(coreId_, f));
        }
        PipeBarrier<PIPE_ALL>();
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
                    const uint32_t taskFirst = smallTasks;
                    ++smallCount;
                    smallTasks += tasks;
                    const bool direct = Li20Fix2QDirect(tile.word1);
                    const bool partial = Li20Fix2QPartialEligible(tile.word1);
                    const uint32_t firstCore = Li20Fix2QFirstCore(tile.word1);
                    const uint32_t lastCore = Li20Fix2QLastCore(tile.word1);
                    Require(firstCore <= lastCore);
                    // Stage-6 Round 1: a multi-task small tile may be owned whole by
                    // one core (query-parallel direct) instead of KV-split partials.
                    Require(direct == (tasks >= 1U && (tasks == 1U || firstCore == lastCore)));
                    Require(partial == (!direct && tasks > 1U));
                    if (direct && tasks > 1U && firstCore == coreId_) {
                        // The sole owner must cover every task of the tile so no
                        // output row is partially computed or written by two cores.
                        Require(taskFirst >= coreUb_.GetValue(LI20C_SMALL_TASK_LO) &&
                                taskFirst + tasks <= coreUb_.GetValue(LI20C_SMALL_TASK_HI));
                    }
                    hasPartialTiles_ = hasPartialTiles_ || partial;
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

    // Stage-6 Round 2: strided-repeat score extraction over full 16-lane N blocks
    // (plus one masked tail) instead of per-16-column scalar Muls/Add chains.
    // Preserves the exact FP32 tree (h0*w0 + h1*w1) + (h2*w2 + h3*w3) per group.
    __aicore__ inline void ConsumeScoreChunk(const LocalTensor<float>& cHead0, uint32_t srcRepStrideBlocks,
                                             const LocalTensor<float>& scoreOut,
                                             float w0, float w1, float w2, float w3,
                                             uint64_t mask, uint8_t repeats, uint32_t scratchOffset)
    {
        // 4 x 2 KiB = 8 KiB scratch (up to 512 fp32 lanes per head for an N=512
        // cube chunk); remains inside the caller's post-cube merge window
        // (STREAM_VALUES_OFFSET 208..216 KiB or SMALL_MERGE_OFFSET 112..144 KiB),
        // never aliasing the small-path row3 cache at 208 KiB.
        LocalTensor<float> h0 = arena_[scratchOffset].template ReinterpretCast<float>();
        LocalTensor<float> h1 = arena_[scratchOffset + 512U * sizeof(float)].template ReinterpretCast<float>();
        LocalTensor<float> h2 = arena_[scratchOffset + 1024U * sizeof(float)].template ReinterpretCast<float>();
        LocalTensor<float> h3 = arena_[scratchOffset + 1536U * sizeof(float)].template ReinterpretCast<float>();
        const UnaryRepeatParams mulParams(1U, 1U, 2U, static_cast<uint8_t>(srcRepStrideBlocks));
        const BinaryRepeatParams addParams(1U, 1U, 1U, 2U, 2U, 2U);
        Muls(h0, cHead0[0U * 16U], w0, mask, repeats, mulParams);
        Muls(h1, cHead0[1U * 16U], w1, mask, repeats, mulParams);
        Muls(h2, cHead0[2U * 16U], w2, mask, repeats, mulParams);
        Muls(h3, cHead0[3U * 16U], w3, mask, repeats, mulParams);
        PipeBarrier<PIPE_V>();
        Add(h0, h0, h1, mask, repeats, addParams);
        Add(h2, h2, h3, mask, repeats, addParams);
        PipeBarrier<PIPE_V>();
        Add(scoreOut, h0, h2, mask, repeats, addParams);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ConsumeScoreRow(const LiV2QTile& tile, const LiV2Batch& batch,
                                           uint32_t half, uint32_t row, uint32_t cubeIndex,
                                           uint32_t groupStart, uint32_t validGroups, uint32_t qRows,
                                           uint32_t scratchOffset)
    {
        const uint32_t localRow = row;
        const uint32_t globalQRow = Li20Fix2QQStart(tile.word0) + half * 16U + row;
        const uint32_t globalRow = batch.word[LI20B_GLOBAL_ROW_BEGIN] + globalQRow;
        // Load the 4 FP32 row weights once per row (scalar Muls operands, no
        // Gather). weightsGm_ rows are 16B apart, so odd globalRow is only
        // 16B-aligned: read the containing aligned 32B (8-float) window when
        // fully in-bounds, and fall back to the guarded tail copy on the last
        // odd row so no GM read crosses totalQuery_ * 4.
        const uint32_t weightElemBase = static_cast<uint32_t>(globalRow) * 4U;
        const uint32_t alignedElemBase = weightElemBase & ~7U;
        const uint32_t weightShift = weightElemBase & 7U;
        float w0, w1, w2, w3;
        if (alignedElemBase + 8U <= totalQuery_ * 4U) {
            PipeBarrier<PIPE_ALL>();
            DataCopy(weightUb_, weightsGm_[alignedElemBase], 8U);
            PipeBarrier<PIPE_ALL>();
            w0 = weightUb_.GetValue(weightShift + 0U);
            w1 = weightUb_.GetValue(weightShift + 1U);
            w2 = weightUb_.GetValue(weightShift + 2U);
            w3 = weightUb_.GetValue(weightShift + 3U);
        } else {
            CopyWeights32B(weightUb_, weightsGm_[weightElemBase]);
            w0 = weightUb_.GetValue(0U);
            w1 = weightUb_.GetValue(1U);
            w2 = weightUb_.GetValue(2U);
            w3 = weightUb_.GetValue(3U);
        }
        LocalTensor<float> cUb = arena_[ARENA_C_OFFSET].template ReinterpretCast<float>();
        LocalTensor<float> score = ScoreValues(localRow)[cubeIndex * 128U];
        // 310P GetTensorC<UB, NZ> layout for [M=qRows*4, N=validGroups] is N-major:
        //   offset = (nBlock * mBlocks + m/16) * 256 + (m%16)*16 + j
        // (16x16 fp32 fractal, 256 floats per N-block row-fractal). Repeats step
        // nBlock by srcRepStride = mBlocks*32 (32B blocks) and write contiguous
        // 16-float blocks (dstRepStride = 2). Padding lanes in ScoreValues beyond
        // validGroups are never touched and keep their NEG_INF sentinel.
        const uint32_t mBlocks = (qRows + 3U) / 4U;
        const uint32_t srcRepStrideBlocks = mBlocks * 32U;
        const uint32_t cRowBase = ((localRow >> 2U) * 256U) + ((localRow & 3U) * 64U);
        const uint32_t fullRepeats = validGroups / 16U;
        const uint32_t tail = validGroups % 16U;
        if (fullRepeats != 0U) {
            ConsumeScoreChunk(cUb[cRowBase], srcRepStrideBlocks, score, w0, w1, w2, w3,
                              16U, static_cast<uint8_t>(fullRepeats), scratchOffset);
        }
        if (tail != 0U) {
            const uint32_t n0 = fullRepeats * 16U;
            ConsumeScoreChunk(cUb[cRowBase + fullRepeats * mBlocks * 256U], srcRepStrideBlocks,
                              score[n0], w0, w1, w2, w3, tail, 1U, scratchOffset);
        }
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
        uint32_t runningMask = 0U;
        for (uint32_t task = 0; task < taskCount; ++task) {
            for (uint32_t row = 0; row < rows; ++row) {
                Duplicate(ScoreValues(row).template ReinterpretCast<int32_t>(), NEG_INF_BITS, TOPK_ITEMS);
            }
            PipeBarrier<PIPE_V>();
            const uint32_t chunkN = cube_.ChunkGroups(rows);
            for (uint32_t chunkStart = 0; chunkStart < 512U; chunkStart += chunkN) {
                const uint32_t groupStart = task * 512U + chunkStart;
                if (groupStart >= maxGroups) {
                    break;
                }
                const uint32_t validChunk = maxGroups - groupStart < chunkN ? maxGroups - groupStart : chunkN;
                LocalTensor<float> cUb = arena_[ARENA_C_OFFSET].template ReinterpretCast<float>();
                cube_.ComputeCube(pageTableUb_, groupStart, validChunk, cUb);
                for (uint32_t row = 0; row < rows; ++row) {
                    const uint32_t visible = VisibleGroups(batch, Li20Fix2QQStart(tile.word0), half * 16U + row);
                    if (groupStart < visible) {
                        const uint32_t validRow = visible - groupStart < chunkN ? visible - groupStart : chunkN;
                        ConsumeScoreRow(tile, batch, half, row, chunkStart / 128U, groupStart, validRow, rows,
                                        STREAM_VALUES_OFFSET);
                    }
                }
            }
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t visible = VisibleGroups(batch, Li20Fix2QQStart(tile.word0), half * 16U + row);
                LocalTensor<int32_t> current = arena_[FULL_MERGE_OFFSET].template ReinterpretCast<int32_t>();
                PrepareCurrentIndices(current, visible, task);
                const bool runningEmpty = ((runningMask >> row) & 1U) == 0U;
                ProcessFullTopKRow(arena_, ScoreValues(row), current, RunningValues(row), RunningIndices(row),
                                   task >= 2U, runningEmpty);
                if (visible > 0U) {
                    runningMask |= (1U << row);
                }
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
        uint32_t runningMask = 0U;
        for (uint32_t taskId = taskLo; taskId < taskHi; ++taskId) {
            const uint32_t task = taskId - firstTask;
            for (uint32_t row = 0; row < rows; ++row) {
                Duplicate(ScoreValues(row).template ReinterpretCast<int32_t>(), NEG_INF_BITS, TOPK_ITEMS);
            }
            PipeBarrier<PIPE_V>();
            const uint32_t chunkN = cube_.ChunkGroups(rows);
            for (uint32_t chunkStart = 0; chunkStart < 512U; chunkStart += chunkN) {
                const uint32_t groupStart = task * 512U + chunkStart;
                if (groupStart >= maxGroups) {
                    break;
                }
                const uint32_t validChunk = maxGroups - groupStart < chunkN ? maxGroups - groupStart : chunkN;
                LocalTensor<float> cUb = arena_[ARENA_C_OFFSET].template ReinterpretCast<float>();
                cube_.ComputeCube(pageTableUb_, groupStart, validChunk, cUb);
                for (uint32_t row = 0; row < rows; ++row) {
                    const uint32_t visible = VisibleGroups(batch, Li20Fix2QQStart(tile.word0), row);
                    if (groupStart < visible) {
                        const uint32_t validRow = visible - groupStart < chunkN ? visible - groupStart : chunkN;
                        ConsumeScoreRow(tile, batch, 0U, row, chunkStart / 128U, groupStart, validRow, rows,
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
                const bool runningEmpty = ((runningMask >> row) & 1U) == 0U;
                ProcessCachedTopKRow(arena_, ScoreValues(row), current, cache, cacheCount[row], flush,
                                     RunningValues(row), RunningIndices(row), runningEmpty);
                if (flush && visible > 0U) {
                    runningMask |= (1U << row);
                }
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
    uint32_t qTileCacheGroup_ = UINT32_MAX;
    uint32_t scheduleMode_ = 0;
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
    TBuf<TPosition::VECCALC> schedDirBuf_;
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
    LocalTensor<uint32_t> schedDirUb_;
    LiV2Arch20Cube cube_;
};

} // namespace LIV2Arch20
#endif // LIGHTNING_INDEXER_V2_KERNEL_ARCH20_H
