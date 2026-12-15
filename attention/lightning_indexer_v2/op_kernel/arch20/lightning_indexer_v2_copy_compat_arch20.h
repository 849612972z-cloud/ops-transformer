/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LIGHTNING_INDEXER_V2_COPY_COMPAT_ARCH20_H
#define LIGHTNING_INDEXER_V2_COPY_COMPAT_ARCH20_H

#include "kernel_operator.h"

#if defined(ASCENDC_CPU_DEBUG)
#include <cstdlib>
#endif

namespace LIV2Arch20 {
using namespace AscendC;

constexpr uint32_t COPY_BLOCK_BYTES = 32U;
constexpr uint32_t COPY_U32_PER_BLOCK = COPY_BLOCK_BYTES / sizeof(uint32_t);

// All bulk transfers are 32-byte aligned. A residue is staged only once per
// descriptor/weight row and is capped at seven elements by construction.
__aicore__ inline void LiV2Fatal()
{
#if defined(ASCENDC_CPU_DEBUG)
    std::abort();
#else
    // Report a device task failure so peers at SyncAll can be torn down by
    // the runtime. Returning from just this core would strand those peers.
    trap();
#endif
}

__aicore__ inline void CopyU32WithTail(const LocalTensor<uint32_t>& dst, const GlobalTensor<uint32_t>& src,
                                       uint32_t count, uint32_t capacity)
{
    Duplicate(dst, 0U, capacity);
    // The op is compiled with --cce-auto-sync=off: the scalar tail stores below
    // must not race the vector Duplicate (observed as zeroed weights on cubes
    // 1..3). Order V before S explicitly.
    PipeBarrier<PIPE_ALL>();
    const uint32_t aligned = count / COPY_U32_PER_BLOCK * COPY_U32_PER_BLOCK;
    if (aligned != 0U) {
        DataCopy(dst, src, aligned);
    }
    const uint32_t tail = count - aligned;
    for (uint32_t i = 0; i < tail; ++i) {
        dst.SetValue(aligned + i, src.GetValue(aligned + i));
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void CopyI32WithTail(const LocalTensor<int32_t>& dst, const GlobalTensor<int32_t>& src,
                                       uint32_t count, uint32_t capacity)
{
    LocalTensor<uint32_t> dstBits = dst.template ReinterpretCast<uint32_t>();
    GlobalTensor<uint32_t> srcBits;
    srcBits.SetGlobalBuffer((__gm__ uint32_t*)src.GetPhyAddr(), count);
    CopyU32WithTail(dstBits, srcBits, count, capacity);
}

__aicore__ inline void CopyWeights32B(const LocalTensor<float>& dst, const GlobalTensor<float>& src)
{
    LocalTensor<uint32_t> dstBits = dst.template ReinterpretCast<uint32_t>();
    GlobalTensor<uint32_t> srcBits;
    srcBits.SetGlobalBuffer((__gm__ uint32_t*)src.GetPhyAddr(), 4U);
    CopyU32WithTail(dstBits, srcBits, 4U, 8U);
}

__aicore__ inline void CopyWords(const LocalTensor<uint32_t>& dst, const GlobalTensor<uint32_t>& src,
                                 uint32_t count)
{
    DataCopy(dst, src, count);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void WriteIndices512(const GlobalTensor<int32_t>& dst, const LocalTensor<int32_t>& src)
{
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst, src, 512);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void WriteValues512(const GlobalTensor<float>& dst, const LocalTensor<float>& src)
{
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst, src, 512);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void VecCopyI32(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src,
                                  uint32_t count)
{
    Adds(dst, src, 0, count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void VecCopyU32(const LocalTensor<uint32_t>& dst, const LocalTensor<uint32_t>& src,
                                  uint32_t count)
{
    LocalTensor<int32_t> dstSigned = dst.template ReinterpretCast<int32_t>();
    LocalTensor<int32_t> srcSigned = src.template ReinterpretCast<int32_t>();
    VecCopyI32(dstSigned, srcSigned, count);
}

} // namespace LIV2Arch20
#endif // LIGHTNING_INDEXER_V2_COPY_COMPAT_ARCH20_H
