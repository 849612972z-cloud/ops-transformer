/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LIGHTNING_INDEXER_V2_SERVICE_VECTOR_ARCH20_H
#define LIGHTNING_INDEXER_V2_SERVICE_VECTOR_ARCH20_H

#include "lightning_indexer_v2_vector.h"

namespace LIV2Arch20 {
using namespace AscendC;

constexpr uint32_t ARENA_BYTES = 224U * 1024U;
constexpr uint32_t ARENA_C_OFFSET = 0U;
constexpr uint32_t ARENA_SCORE_OFFSET = 64U * 1024U;
constexpr uint32_t ARENA_RUNNING_OFFSET = 96U * 1024U;
constexpr uint32_t ARENA_CACHE_OFFSET = 160U * 1024U;
constexpr uint32_t FULL_MERGE_OFFSET = 160U * 1024U;
constexpr uint32_t FULL_SORT_TMP_OFFSET = 192U * 1024U;
constexpr uint32_t STREAM_VALUES_OFFSET = 208U * 1024U;
constexpr uint32_t STREAM_INDICES_OFFSET = 216U * 1024U;
constexpr uint32_t SMALL_MERGE_OFFSET = 112U * 1024U;
constexpr uint32_t SMALL_SORT_TMP_OFFSET = 144U * 1024U;
constexpr uint32_t PROPOSAL_BYTES = TOPK_ITEMS * PROPOSAL_FLOATS * sizeof(float);
constexpr uint32_t COMPACT_BYTES = 2U * TOPK_ITEMS * sizeof(float);
constexpr uint32_t CACHE_SLOT_FLOATS = 2U * TOPK_ITEMS;

__aicore__ inline void MergeCompactPair(const LocalTensor<float>& values0,
                                        const LocalTensor<int32_t>& indices0,
                                        const LocalTensor<float>& values1,
                                        const LocalTensor<int32_t>& indices1,
                                        const LocalTensor<float>& outValues,
                                        const LocalTensor<int32_t>& outIndices,
                                        LocalTensor<float>& proposals0,
                                        LocalTensor<float>& proposals1,
                                        const LocalTensor<float>& merged, LocalTensor<float>& concatTmp)
{
    CompactToProposals(values0, indices0, proposals0, concatTmp);
    CompactToProposals(values1, indices1, proposals1, concatTmp);
    MrgSortSrcList<float> srcList(proposals0, proposals1, {}, {});
    const uint16_t counts[4] = {TOPK_ITEMS, TOPK_ITEMS, 0U, 0U};
    uint32_t sortedNum[4] = {0U, 0U, 0U, 0U};
    MrgSort<float, true>(merged, srcList, counts, sortedNum, 0b0011, 1);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint32_t> unsignedOut = outIndices.template ReinterpretCast<uint32_t>();
    Extract(outValues, unsignedOut, merged, TOPK_REPEAT);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ProcessFullTopKRow(const LocalTensor<uint8_t>& arena,
                                          const LocalTensor<float>& score,
                                          const LocalTensor<int32_t>& indices,
                                          const LocalTensor<float>& runningValues,
                                          const LocalTensor<int32_t>& runningIndices, bool streaming,
                                          bool runningEmpty)
{
    LocalTensor<float> concat = arena[0].template ReinterpretCast<float>();
    LocalTensor<float> sorted = arena[16U * 1024U].template ReinterpretCast<float>();
    LocalTensor<float> runningProposals = arena[32U * 1024U].template ReinterpretCast<float>();
    LocalTensor<float> merged = arena[FULL_MERGE_OFFSET].template ReinterpretCast<float>();
    LocalTensor<float> sortTmp = arena[FULL_SORT_TMP_OFFSET].template ReinterpretCast<float>();
    if (streaming) {
        LocalTensor<float> filteredValues = arena[STREAM_VALUES_OFFSET].template ReinterpretCast<float>();
        LocalTensor<int32_t> filteredIndices = arena[STREAM_INDICES_OFFSET].template ReinterpretCast<int32_t>();
        LocalTensor<uint8_t> mask = arena[STREAM_INDICES_OFFSET + COMPACT_BYTES / 2U];
        const float threshold = RunningThreshold(runningValues);
        const uint32_t survivors = FilterStreamingTile(score, indices, threshold, filteredValues, filteredIndices, mask);
        if (survivors == 0U) {
            return;
        }
        BuildSortedProposals(filteredValues, filteredIndices, concat, sorted, sortTmp);
    } else {
        BuildSortedProposals(score, indices, concat, sorted, sortTmp);
    }
    if (runningEmpty) {
        // Stage-6 Round 4: first valid chunk of a row. Running is still all
        // -inf/-1, so extracting the sorted 512 proposals directly is bit-exact
        // with MrgSort(sorted, all--inf) (finite > -inf; -inf ties keep queue 0
        // and carry label -1 in both queues).
        LocalTensor<uint32_t> unsignedIndices = runningIndices.template ReinterpretCast<uint32_t>();
        Extract(runningValues, unsignedIndices, sorted, TOPK_REPEAT);
        PipeBarrier<PIPE_V>();
        return;
    }
    MergeTwoIntoRunning(runningValues, runningIndices, sorted, runningProposals, merged, sortTmp);
}

// Small-S1 caches up to four sorted 512-item tiles in compact form. The flush
// tree is fixed and uses only two-way MrgSort, which bounds live FP32 Proposal
// storage independently of the four cached tiles.
__aicore__ inline void ProcessCachedTopKRow(const LocalTensor<uint8_t>& arena,
                                            const LocalTensor<float>& score,
                                            const LocalTensor<int32_t>& indices,
                                            const LocalTensor<float>& cache,
                                            uint32_t cacheCount, bool flush,
                                            const LocalTensor<float>& runningValues,
                                            const LocalTensor<int32_t>& runningIndices,
                                            bool runningEmpty)
{
    LocalTensor<float> concat = arena[0].template ReinterpretCast<float>();
    LocalTensor<float> sorted = arena[16U * 1024U].template ReinterpretCast<float>();
    LocalTensor<float> sortTmp = arena[SMALL_SORT_TMP_OFFSET].template ReinterpretCast<float>();
    LocalTensor<float> merged = arena[SMALL_MERGE_OFFSET].template ReinterpretCast<float>();
    BuildSortedProposals(score, indices, concat, sorted, sortTmp);
    if (runningEmpty && cacheCount == 0U && flush) {
        // Stage-6 Round 4: single-chunk flush with empty running TopK — extract
        // directly, skipping slot Extract, accumulator copy, and merge vs -inf.
        // When flush == false we must still populate cache[0] and leave running
        // untouched (-inf/-1) so later cached tiles merge exactly once.
        LocalTensor<uint32_t> unsignedIndices = runningIndices.template ReinterpretCast<uint32_t>();
        Extract(runningValues, unsignedIndices, sorted, TOPK_REPEAT);
        PipeBarrier<PIPE_V>();
        return;
    }
    LocalTensor<float> slot = cache[cacheCount * CACHE_SLOT_FLOATS];
    LocalTensor<int32_t> slotIndices = slot[TOPK_ITEMS].template ReinterpretCast<int32_t>();
    LocalTensor<uint32_t> slotUnsigned = slotIndices.template ReinterpretCast<uint32_t>();
    Extract(slot, slotUnsigned, sorted, TOPK_REPEAT);
    PipeBarrier<PIPE_V>();
    ++cacheCount;
    if (!flush) {
        return;
    }

    // Accumulator A/B live in the first 8KiB. Proposal scratch starts at 16KiB.
    LocalTensor<float> accumA = arena[0].template ReinterpretCast<float>();
    LocalTensor<int32_t> accumAIndices = accumA[TOPK_ITEMS].template ReinterpretCast<int32_t>();
    LocalTensor<float> accumB = arena[COMPACT_BYTES].template ReinterpretCast<float>();
    LocalTensor<int32_t> accumBIndices = accumB[TOPK_ITEMS].template ReinterpretCast<int32_t>();
    LocalTensor<float> props0 = arena[16U * 1024U].template ReinterpretCast<float>();
    LocalTensor<float> props1 = arena[32U * 1024U].template ReinterpretCast<float>();
    if (runningEmpty) {
        // Stage-6 Round 4: multi-chunk first flush. Merge the cached tiles and
        // write the final merge directly into runningValues/Indices instead of
        // merging the accumulator against all--inf a second time. None of
        // accumA/accumB/props0/props1/merged/sortTmp/cache alias Running (96..112KiB).
        VecCopyI32(accumA.template ReinterpretCast<int32_t>(), cache.template ReinterpretCast<int32_t>(),
                   CACHE_SLOT_FLOATS);
        bool aIsCurrent = true;
        for (uint32_t i = 1; i + 1U < cacheCount; ++i) {
            LocalTensor<float> src = cache[i * CACHE_SLOT_FLOATS];
            LocalTensor<int32_t> srcIndices = src[TOPK_ITEMS].template ReinterpretCast<int32_t>();
            if (aIsCurrent) {
                MergeCompactPair(accumA, accumAIndices, src, srcIndices, accumB, accumBIndices,
                                 props0, props1, merged, sortTmp);
            } else {
                MergeCompactPair(accumB, accumBIndices, src, srcIndices, accumA, accumAIndices,
                                 props0, props1, merged, sortTmp);
            }
            aIsCurrent = !aIsCurrent;
        }
        LocalTensor<float> lastSrc = cache[(cacheCount - 1U) * CACHE_SLOT_FLOATS];
        LocalTensor<int32_t> lastIndices = lastSrc[TOPK_ITEMS].template ReinterpretCast<int32_t>();
        if (aIsCurrent) {
            MergeCompactPair(accumA, accumAIndices, lastSrc, lastIndices,
                             runningValues, runningIndices, props0, props1, merged, sortTmp);
        } else {
            MergeCompactPair(accumB, accumBIndices, lastSrc, lastIndices,
                             runningValues, runningIndices, props0, props1, merged, sortTmp);
        }
        return;
    }
    VecCopyI32(accumA.template ReinterpretCast<int32_t>(), cache.template ReinterpretCast<int32_t>(),
               CACHE_SLOT_FLOATS);
    bool aIsCurrent = true;
    for (uint32_t i = 1; i < cacheCount; ++i) {
        LocalTensor<float> src = cache[i * CACHE_SLOT_FLOATS];
        LocalTensor<int32_t> srcIndices = src[TOPK_ITEMS].template ReinterpretCast<int32_t>();
        if (aIsCurrent) {
            MergeCompactPair(accumA, accumAIndices, src, srcIndices, accumB, accumBIndices,
                             props0, props1, merged, sortTmp);
        } else {
            MergeCompactPair(accumB, accumBIndices, src, srcIndices, accumA, accumAIndices,
                             props0, props1, merged, sortTmp);
        }
        aIsCurrent = !aIsCurrent;
    }
    LocalTensor<float> cachedValues = aIsCurrent ? accumA : accumB;
    LocalTensor<int32_t> cachedIndices = aIsCurrent ? accumAIndices : accumBIndices;
    MergeCompactPair(cachedValues, cachedIndices, runningValues, runningIndices,
                     runningValues, runningIndices, props0, props1, merged, sortTmp);
}

// Deterministic LD primitive. The caller supplies proposals in core-slot order.
__aicore__ inline void ProcessDeterministicLD(const LocalTensor<float>& p0, const LocalTensor<float>& p1,
                                              const LocalTensor<float>& p2, const LocalTensor<float>& p3,
                                              uint32_t proposalCount, const LocalTensor<float>& merged,
                                              const LocalTensor<float>& outValues,
                                              const LocalTensor<int32_t>& outIndices)
{
    MergeFourToCompact(p0, p1, p2, p3, proposalCount, merged, outValues, outIndices);
}

} // namespace LIV2Arch20
#endif // LIGHTNING_INDEXER_V2_SERVICE_VECTOR_ARCH20_H
