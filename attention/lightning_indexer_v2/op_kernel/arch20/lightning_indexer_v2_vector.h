/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LIGHTNING_INDEXER_V2_VECTOR_ARCH20_H
#define LIGHTNING_INDEXER_V2_VECTOR_ARCH20_H

#include "kernel_operator.h"
#include "lightning_indexer_v2_copy_compat_arch20.h"

namespace LIV2Arch20 {
using namespace AscendC;

constexpr int32_t NEG_INF_BITS = static_cast<int32_t>(0xff800000U);
constexpr uint32_t PROPOSAL_FLOATS = 8U;
constexpr uint32_t TOPK_ITEMS = 512U;
constexpr uint32_t TOPK_REPEAT = TOPK_ITEMS / 16U;
constexpr uint32_t COMPACT_VALUES_FLOATS = TOPK_ITEMS;
constexpr uint32_t COMPACT_INDICES_FLOATS = TOPK_ITEMS;
constexpr uint32_t PROPOSAL_BUFFER_FLOATS = TOPK_ITEMS * PROPOSAL_FLOATS;
constexpr uint32_t MERGE_TWO_BUFFER_FLOATS = 2U * PROPOSAL_BUFFER_FLOATS;
constexpr uint32_t MERGE_FOUR_BUFFER_FLOATS = 4U * PROPOSAL_BUFFER_FLOATS;

__aicore__ inline void InitCompactTopK(const LocalTensor<float>& values, const LocalTensor<int32_t>& indices)
{
    Duplicate(values.template ReinterpretCast<int32_t>(), NEG_INF_BITS, TOPK_ITEMS);
    Duplicate(indices, -1, TOPK_ITEMS);
    PipeBarrier<PIPE_V>();
}

// 310P (V200) Region Proposal layout is 32B / 16 elements per iteration: the
// score lives in float slot 4 and the label bits in float slot 5. Concat() on
// V200 writes the proposal into its `tmp` argument and re-points the output
// handle at that tmp (arch22 instead aliases the output to `src`), so the
// arch22-style composition aliases the proposal buffer with Sort's tmp and,
// worse, makes both MergeCompactPair proposal lists the same buffer. Build the
// proposals explicitly in the caller-provided buffer instead.
constexpr int32_t PROPOSAL_SCORE_SLOT = 4;
constexpr int32_t PROPOSAL_LABEL_SLOT = 5;

__aicore__ inline void BuildSortedProposals(const LocalTensor<float>& values, const LocalTensor<int32_t>& indices,
                                            LocalTensor<float>& concat, const LocalTensor<float>& sorted,
                                            LocalTensor<float>& sortTmp)
{
    // DoFullSort derives the merge depth from concat.GetSize(); declare the
    // proposal count (512), not the 4096 floats the 32B-per-item array spans.
    concat.SetSize(TOPK_ITEMS);
    ProposalConcat(concat, values, TOPK_REPEAT, PROPOSAL_SCORE_SLOT);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint32_t> unsignedIndices = indices.template ReinterpretCast<uint32_t>();
    Sort<float, true>(sorted, concat, unsignedIndices, sortTmp, TOPK_REPEAT);
    PipeBarrier<PIPE_V>();
}

// Compact running TopK is already ordered. Rebuild the 32-byte FP32 Region
// Proposal representation without sorting it a second time.
__aicore__ inline void CompactToProposals(const LocalTensor<float>& values, const LocalTensor<int32_t>& indices,
                                          LocalTensor<float>& proposals, LocalTensor<float>& concatTmp)
{
    (void)concatTmp;
    ProposalConcat(proposals, values, TOPK_REPEAT, PROPOSAL_SCORE_SLOT);
    PipeBarrier<PIPE_V>();
    LocalTensor<float> labelBits = indices.template ReinterpretCast<float>();
    ProposalConcat(proposals, labelBits, TOPK_REPEAT, PROPOSAL_LABEL_SLOT);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeTwoIntoRunning(const LocalTensor<float>& runningValues,
                                           const LocalTensor<int32_t>& runningIndices,
                                           const LocalTensor<float>& currentSorted,
                                           LocalTensor<float>& runningProposals,
                                           const LocalTensor<float>& merged, LocalTensor<float>& concatTmp)
{
    CompactToProposals(runningValues, runningIndices, runningProposals, concatTmp);
    MrgSortSrcList<float> srcList(currentSorted, runningProposals, {}, {});
    const uint16_t counts[4] = {TOPK_ITEMS, TOPK_ITEMS, 0U, 0U};
    uint32_t sortedNum[4] = {0U, 0U, 0U, 0U};
    MrgSort<float, true>(merged, srcList, counts, sortedNum, 0b0011, 1);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint32_t> unsignedIndices = runningIndices.template ReinterpretCast<uint32_t>();
    Extract(runningValues, unsignedIndices, merged, TOPK_REPEAT);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeFourToCompact(const LocalTensor<float>& p0, const LocalTensor<float>& p1,
                                          const LocalTensor<float>& p2, const LocalTensor<float>& p3,
                                          uint32_t proposalCount, const LocalTensor<float>& merged,
                                          const LocalTensor<float>& outValues,
                                          const LocalTensor<int32_t>& outIndices)
{
    if (proposalCount == 0U) {
        InitCompactTopK(outValues, outIndices);
        return;
    }
    if (proposalCount == 1U) {
        LocalTensor<uint32_t> unsignedIndices = outIndices.template ReinterpretCast<uint32_t>();
        Extract(outValues, unsignedIndices, p0, TOPK_REPEAT);
        PipeBarrier<PIPE_V>();
        return;
    }
    MrgSortSrcList<float> srcList(p0, p1, p2, p3);
    const uint16_t counts[4] = {TOPK_ITEMS, TOPK_ITEMS, TOPK_ITEMS, TOPK_ITEMS};
    uint32_t sortedNum[4] = {0U, 0U, 0U, 0U};
    const uint32_t validBit = (1U << proposalCount) - 1U;
    MrgSort<float, false>(merged, srcList, counts, sortedNum, validBit, 1);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint32_t> unsignedIndices = outIndices.template ReinterpretCast<uint32_t>();
    Extract(outValues, unsignedIndices, merged, TOPK_REPEAT);
    PipeBarrier<PIPE_V>();
}

// Streaming mode: discard entries below the running 512th score, compact the
// survivors with 32-byte-aligned GatherMask views, and merge the padded result.
// A zero-survivor tile is a real no-op, not a fallback to another TopK path.
__aicore__ inline uint32_t FilterStreamingTile(const LocalTensor<float>& values,
                                               const LocalTensor<int32_t>& indices, float threshold,
                                               const LocalTensor<float>& filteredValues,
                                               const LocalTensor<int32_t>& filteredIndices,
                                               const LocalTensor<uint8_t>& mask)
{
    InitCompactTopK(filteredValues, filteredIndices);
    CompareScalar(mask, values, threshold, CMPMODE::GE, TOPK_ITEMS);
    PipeBarrier<PIPE_V>();
    GatherMaskParams params;
    params.repeatTimes = 1;
    params.src0BlockStride = 1;
    params.src0RepeatStride = 8;
    params.src1RepeatStride = 1;
    uint64_t valueCount = 0;
    uint64_t indexCount = 0;
    GatherMask(filteredValues, values, mask.template ReinterpretCast<uint32_t>(), true,
               static_cast<uint32_t>(TOPK_ITEMS), params, valueCount);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint32_t> unsignedIndices = indices.template ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> filteredUnsigned = filteredIndices.template ReinterpretCast<uint32_t>();
    GatherMask(filteredUnsigned, unsignedIndices, mask.template ReinterpretCast<uint32_t>(), true,
               static_cast<uint32_t>(TOPK_ITEMS), params, indexCount);
    SetFlag<HardEvent::V_S>(EVENT_ID4);
    WaitFlag<HardEvent::V_S>(EVENT_ID4);
    const uint32_t selected = static_cast<uint32_t>(AscendCUtils::GetRsvdCnt());
    return selected > TOPK_ITEMS ? 0U : selected;
}

__aicore__ inline float RunningThreshold(const LocalTensor<float>& runningValues)
{
    PipeBarrier<PIPE_ALL>();
    return runningValues.GetValue(TOPK_ITEMS - 1U);
}

} // namespace LIV2Arch20
#endif // LIGHTNING_INDEXER_V2_VECTOR_ARCH20_H
