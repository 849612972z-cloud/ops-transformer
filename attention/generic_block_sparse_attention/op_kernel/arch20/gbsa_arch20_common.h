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
 * \file gbsa_arch20_common.h
 * \brief Shared definitions of the Davinci-m200 (Ascend310P / __NPU_ARCH__ == 2002) GBSA kernel.
 *
 * Product contract of the arch20 path (see analysis + stage1):
 *   FP16 Q/K/V, D = 256, TND Q, paged PA_BBND KV with pageTokens in {64, 128},
 *   mode A (per-query, blockShape [1, 4], causal + optional residual block),
 *   quantType = 0, softmaxPrecision = 0, no LSE output.
 * Union mode (maskType = 3) is rejected on the host for now and only carries a
 * fail-loud kernel skeleton (Milestone B).
 */
#ifndef GBSA_ARCH20_COMMON_H
#define GBSA_ARCH20_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"

#include "../kernel_common.hpp"
#include "../generic_block_sparse_attention_metadata_kernel.h"
// Declares the NpuArch namespace used by the shared sparse-copy layout adapter.
#include "../attn_infra/layout/gbsa_layout.hpp"

namespace GbsaKernelArch20 {

using namespace AscendC;

using GbsaTilingArch20 = GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData;
using GbsaMetadataArch20 = GbsaMetadata::Metadata;

// ---------------------------------------------------------------------------
// Fixed product geometry. The host tiling rejects anything else, so these are
// compile-time contracts rather than runtime options.
// ---------------------------------------------------------------------------
constexpr uint32_t HEAD_DIM = 256U;         // D
constexpr uint32_t Q_ROWS_PAD = 16U;        // ceil16(groupSize), groupSize <= 16
constexpr uint32_t MAX_GROUP_SIZE = 16U;    // mirrors the source GBSA_MAX_GROUP_SIZE
constexpr uint32_t KV_TILE_TOKENS = 512U;   // kvBaseTile for mode A
constexpr uint32_t BLOCK_Y = 4U;            // sparse block shape [x=1, y=4]
constexpr uint32_t BLOCK_X = 1U;            // mode A
constexpr uint32_t NZ_FRACTAL_ELEMS = 256U; // 16 x 16 fp32/half
constexpr uint32_t S_TILE_ELEMS = Q_ROWS_PAD * KV_TILE_TOKENS; // fp32 S NZ (padded)
constexpr uint32_t P_TILE_ELEMS = Q_ROWS_PAD * KV_TILE_TOKENS; // fp16 P NZ (padded)
constexpr uint32_t O_TILE_ELEMS = Q_ROWS_PAD * HEAD_DIM;       // fp32 O NZ (padded)
constexpr uint32_t MAX_TILELLIS_16 = 16U;

// Mask sentinel. S is masked to this value, so exp(S - m) underflows to exactly
// zero in fp32 and the fp16 P cast yields +0.
constexpr float NEG_INF_VALUE = -3.0e38F;

// Workspace scratch sizing (bytes per core).
constexpr uint32_t ZERO_SCRATCH_BYTES = 32U * 1024U;
// Soft barrier: 8 int32 words per core (AscendC SoftSyncAll layout).
constexpr uint32_t BARRIER_WORDS_PER_CORE = 8U;

// ---------------------------------------------------------------------------
// Kernel parameters (entry signature order of generic_block_sparse_attention).
// ---------------------------------------------------------------------------
struct GbsaKernelParamsArch20 {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR sparseBlockIdx;
    GM_ADDR sparseBlockCount;
    GM_ADDR metaData;
    GM_ADDR cuSeqLengths;
    GM_ADDR cuSeqLengthsKv;
    GM_ADDR sequsedQ;
    GM_ADDR sequsedKv;
    GM_ADDR blockTable;
    GM_ADDR o;
    GM_ADDR softmaxLse;
    GM_ADDR workSpace;
    GM_ADDR tiling;
    GM_ADDR attenMask;

    __aicore__ inline GbsaKernelParamsArch20() {}
    __aicore__ inline GbsaKernelParamsArch20(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR sparseBlockIdx_,
                                             GM_ADDR sparseBlockCount_, GM_ADDR metaData_, GM_ADDR cuSeqLengths_,
                                             GM_ADDR cuSeqLengthsKv_, GM_ADDR sequsedQ_, GM_ADDR sequsedKv_,
                                             GM_ADDR blockTable_, GM_ADDR o_, GM_ADDR softmaxLse_, GM_ADDR workSpace_,
                                             GM_ADDR tiling_, GM_ADDR attenMask_ = nullptr)
        : q(q_),
          k(k_),
          v(v_),
          sparseBlockIdx(sparseBlockIdx_),
          sparseBlockCount(sparseBlockCount_),
          metaData(metaData_),
          cuSeqLengths(cuSeqLengths_),
          cuSeqLengthsKv(cuSeqLengthsKv_),
          sequsedQ(sequsedQ_),
          sequsedKv(sequsedKv_),
          blockTable(blockTable_),
          o(o_),
          softmaxLse(softmaxLse_),
          workSpace(workSpace_),
          tiling(tiling_),
          attenMask(attenMask_)
    {}
};

// ---------------------------------------------------------------------------
// Small integer helpers (no STL on device).
// ---------------------------------------------------------------------------
__aicore__ inline uint32_t MinU32(uint32_t lhs, uint32_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline uint32_t MaxU32(uint32_t lhs, uint32_t rhs)
{
    return lhs > rhs ? lhs : rhs;
}

__aicore__ inline uint32_t CeilDivU32(uint32_t value, uint32_t divisor)
{
    return divisor == 0U ? 0U : (value + divisor - 1U) / divisor;
}

__aicore__ inline uint32_t RoundUpU32(uint32_t value, uint32_t alignment)
{
    return alignment == 0U ? value : (value + alignment - 1U) / alignment * alignment;
}

__aicore__ inline uint32_t Log2Const(uint32_t value)
{
    uint32_t shift = 0U;
    while ((1U << shift) < value) {
        ++shift;
    }
    return shift;
}

// Q/O offsets for TND layout (mode A contract). LSE output is disabled on 310P.
__aicore__ inline uint64_t TensorOffsetTnd(uint64_t storageToken, uint32_t head, uint32_t heads, uint32_t dim)
{
    return (storageToken * heads + head) * dim;
}

// ---------------------------------------------------------------------------
// Padded NZ geometry helpers.
//
// For an NZ tile of `rowCapacity` rows (M padded to 16) and `cols` columns the
// element (m, n) lives at:
//   (n / 16) * rowCapacity * 16 + (m / 16) * 256 + (m % 16) * 16 + (n % 16)
// `rowCapacity` is always a multiple of 16 by construction.
// ---------------------------------------------------------------------------
__aicore__ inline uint32_t NzNzStride(uint32_t rowCapacity)
{
    return rowCapacity * 16U;
}

__aicore__ inline uint32_t NzOffset(uint32_t m, uint32_t n, uint32_t rowCapacity)
{
    return (n / 16U) * NzNzStride(rowCapacity) + (m / 16U) * NZ_FRACTAL_ELEMS + (m % 16U) * 16U + (n % 16U);
}

} // namespace GbsaKernelArch20

#endif // GBSA_ARCH20_COMMON_H
