/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_VECTOR_ARCH20_H
#define TEXT_GATED_RESIDUAL_VECTOR_ARCH20_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)

#include <cstdint>
#include "kernel_operator.h"
#include "../text_gated_residual_tiling_data_arch20.h"

namespace HcArch20 {

static constexpr uint32_t HC20_VEC_CHUNK_F32 = 8192U;
static constexpr uint32_t HC20_VEC_CHUNK_F16 = 8192U;
static constexpr uint32_t HC20_V0_ONEPASS_MAX_H = 2048U;
static constexpr uint32_t HC20_V0_STRIP_H = 1024U;
static constexpr float HC20_EXP_CLAMP = 80.0f;

__aicore__ inline void VecZeroF32(const AscendC::LocalTensor<float>& dst, uint32_t count)
{
    uint32_t offset = 0U;
    while (offset < count) {
        uint32_t chunk = count - offset;
        if (chunk > HC20_VEC_CHUNK_F32) {
            chunk = HC20_VEC_CHUNK_F32;
        }
        AscendC::Duplicate(dst[offset], 0.0f, chunk);
        offset += chunk;
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VecZeroHalf(const AscendC::LocalTensor<half>& dst, uint32_t count)
{
    uint32_t offset = 0U;
    while (offset < count) {
        uint32_t chunk = count - offset;
        if (chunk > HC20_VEC_CHUNK_F16) {
            chunk = HC20_VEC_CHUNK_F16;
        }
        AscendC::Duplicate(dst[offset], static_cast<half>(0.0f), chunk);
        offset += chunk;
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VecCopyF32(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                                  uint32_t count)
{
    uint32_t offset = 0U;
    while (offset < count) {
        uint32_t chunk = count - offset;
        if (chunk > HC20_VEC_CHUNK_F32) {
            chunk = HC20_VEC_CHUNK_F32;
        }
        AscendC::Adds(dst[offset], src[offset], 0.0f, chunk);
        offset += chunk;
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VecAddF32(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src0,
                                 const AscendC::LocalTensor<float>& src1, uint32_t count)
{
    uint32_t offset = 0U;
    while (offset < count) {
        uint32_t chunk = count - offset;
        if (chunk > HC20_VEC_CHUNK_F32) {
            chunk = HC20_VEC_CHUNK_F32;
        }
        AscendC::Add(dst[offset], src0[offset], src1[offset], chunk);
        offset += chunk;
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Mask padded rows [mActual, mPad) in an NZ fp32 tensor [nPad/16, mPad, 16] to 0.0f.
// Mandatory on dav-m200 because GetTensorC leaves stale L1 residue in padded rows.
__aicore__ inline void ZeroPaddedRowsF32Nz(const AscendC::LocalTensor<float>& nzBuf, uint32_t mActual, uint32_t mPad,
                                           uint32_t nPad)
{
    if (mActual >= mPad) {
        return;
    }
    const uint32_t padElems = (mPad - mActual) * 16U;
    const uint32_t nFracs = nPad / 16U;
    for (uint32_t nb = 0U; nb < nFracs; ++nb) {
        AscendC::Duplicate(nzBuf[nb * mPad * 16U + mActual * 16U], 0.0f, padElems);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Mask padded rows [mActual, mPad) in an NZ fp16 tensor [nPad/16, mPad, 16] to 0.0h.
__aicore__ inline void ZeroPaddedRowsHalfNz(const AscendC::LocalTensor<half>& nzBuf, uint32_t mActual, uint32_t mPad,
                                            uint32_t nPad)
{
    if (mActual >= mPad) {
        return;
    }
    const uint32_t padElems = (mPad - mActual) * 16U;
    const uint32_t nFracs = nPad / 16U;
    for (uint32_t nb = 0U; nb < nFracs; ++nb) {
        AscendC::Duplicate(nzBuf[nb * mPad * 16U + mActual * 16U], static_cast<half>(0.0f), padElems);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Two-step WholeReduceSum leaving scalar sum in sumOut[0] on PIPE_V (no PIPE_ALL stall).
// Precondition: 16 <= len <= 2048, len % 16 == 0, src capacity >= AlignUp(len, 64).
__aicore__ inline void ReduceSumStripToUbF32(const AscendC::LocalTensor<float>& sumOut,
                                             const AscendC::LocalTensor<float>& tmpRed,
                                             const AscendC::LocalTensor<float>& src, uint32_t len)
{
    const uint32_t padLen = HcArch20Common::AlignUpU32(len, 64U);
    if (len < padLen) {
        AscendC::Duplicate(src[len], 0.0f, padLen - len);
        AscendC::PipeBarrier<PIPE_V>();
    }
    const int32_t reps = static_cast<int32_t>(padLen / 64U);
    if (reps > 1) {
        AscendC::WholeReduceSum(tmpRed, src, 64, reps, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumOut, tmpRed, reps, 1, 1, 1, 8);
    } else {
        AscendC::WholeReduceSum(sumOut, src, 64, 1, 1, 1, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Compute 1 / sqrt(sumOut[0] * invH + eps) directly on PIPE_V (hardware Sqrt + Div), returning scalar.
__aicore__ inline float FinishInvRmsFromUbF32(const AscendC::LocalTensor<float>& sumUb, float invH, float eps,
                                              const AscendC::LocalTensor<float>& onesBuf,
                                              const AscendC::LocalTensor<float>& invBuf)
{
    AscendC::Muls(sumUb, sumUb, invH, 8U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(sumUb, sumUb, eps, 8U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(sumUb, sumUb, 8U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(invBuf, onesBuf, sumUb, 8U);
    AscendC::PipeBarrier<PIPE_ALL>();
    return invBuf.GetValue(0);
}

// Two-step WholeReduceSum returning float scalar (used for multi-strip H > 2048).
__aicore__ inline float ReduceSumStripF32(const AscendC::LocalTensor<float>& sumOut,
                                          const AscendC::LocalTensor<float>& tmpRed,
                                          const AscendC::LocalTensor<float>& src, uint32_t len)
{
    ReduceSumStripToUbF32(sumOut, tmpRed, src, len);
    AscendC::PipeBarrier<PIPE_ALL>();
    return sumOut.GetValue(0);
}

// Exact fp32 1 / sqrt(sumSq * invH + eps) via hardware vector Sqrt + Div (NOT Rsqrt).
__aicore__ inline float ComputeInvRmsF32(float sumSq, float invH, float eps,
                                         const AscendC::LocalTensor<float>& meanBuf,
                                         const AscendC::LocalTensor<float>& onesBuf,
                                         const AscendC::LocalTensor<float>& invBuf)
{
    const float denom = sumSq * invH + eps;
    AscendC::Duplicate(meanBuf, denom, 8U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(meanBuf, meanBuf, 8U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(invBuf, onesBuf, meanBuf, 8U);
    AscendC::PipeBarrier<PIPE_ALL>();
    return invBuf.GetValue(0);
}

// V0: Per-(row, channel) GemmaRMSNorm writing xNorm in NZ layout [D/16, mPad, 16]
// into per-core wsXnormCore, and zeroing padded rows [mActual, mPad).
__aicore__ inline void RunV0RmsNorm(
    const AscendC::GlobalTensor<half>& xGm, const AscendC::GlobalTensor<float>& gammaGm,
    const AscendC::GlobalTensor<half>& wsXnormCore, const AscendC::LocalTensor<half>& xInUb,
    const AscendC::LocalTensor<float>& xF32Ub, const AscendC::LocalTensor<float>& sqUb,
    const AscendC::LocalTensor<float>& gammaUb, const AscendC::LocalTensor<half>& out16Ub,
    const AscendC::LocalTensor<half>& zeroPadUb, const AscendC::LocalTensor<float>& tmpRedUb,
    const AscendC::LocalTensor<float>& sumUb, const AscendC::LocalTensor<float>& onesSmallUb,
    const AscendC::LocalTensor<float>& meanSmallUb, const AscendC::LocalTensor<float>& invSmallUb,
    uint32_t mWaveStart, uint32_t mActual, uint32_t mPad, uint32_t D, uint32_t H, uint32_t C, float eps,
    uint32_t hasGamma)
{
    const float invH = 1.0f / static_cast<float>(static_cast<int32_t>(H));
    const uint16_t nzDstStride = static_cast<uint16_t>(mPad - 1U);
    AscendC::Duplicate(onesSmallUb, 1.0f, 8U);
    AscendC::Duplicate(sumUb, 1.0f, 8U);
    AscendC::PipeBarrier<PIPE_ALL>();

    if (H <= HC20_V0_ONEPASS_MAX_H) {
        // Fast 1-pass path: full channel row H fits in UB; load gamma once per channel.
        const AscendC::DataCopyParams rowToNz{static_cast<uint16_t>(H / 16U), 1U, 0U, nzDstStride};
        for (uint32_t ch = 0U; ch < C; ++ch) {
            const uint32_t colBase = ch * H;
            if (hasGamma != 0U) {
                AscendC::DataCopy(gammaUb, gammaGm[colBase], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Adds(gammaUb, gammaUb, 1.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (uint32_t m = 0U; m < mActual; ++m) {
                const uint64_t xOff = static_cast<uint64_t>(mWaveStart + m) * D + colBase;
                AscendC::DataCopy(xInUb, xGm[xOff], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(xF32Ub, xInUb, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sqUb, xF32Ub, xF32Ub, H);
                AscendC::PipeBarrier<PIPE_V>();
                ReduceSumStripToUbF32(sumUb, tmpRedUb, sqUb, H);
                const float invRms = FinishInvRmsFromUbF32(sumUb, invH, eps, onesSmallUb, invSmallUb);
                AscendC::Muls(xF32Ub, xF32Ub, invRms, H);
                AscendC::PipeBarrier<PIPE_V>();
                if (hasGamma != 0U) {
                    AscendC::Mul(xF32Ub, xF32Ub, gammaUb, H);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(out16Ub, xF32Ub, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(wsXnormCore[static_cast<uint64_t>(colBase) * mPad + m * 16U], out16Ub, rowToNz);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    } else {
        // General 2-pass strip path for H > 2048 (e.g., H = 2560, 4096).
        for (uint32_t m = 0U; m < mActual; ++m) {
            const uint64_t rowBase = static_cast<uint64_t>(mWaveStart + m) * D;
            for (uint32_t ch = 0U; ch < C; ++ch) {
                const uint32_t colBase = ch * H;
                float sumSq = 0.0f;
                for (uint32_t h0 = 0U; h0 < H; h0 += HC20_V0_STRIP_H) {
                    const uint32_t hs = (H - h0 < HC20_V0_STRIP_H) ? (H - h0) : HC20_V0_STRIP_H;
                    AscendC::DataCopy(xInUb, xGm[rowBase + colBase + h0], hs);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(xF32Ub, xInUb, AscendC::RoundMode::CAST_NONE, hs);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(sqUb, xF32Ub, xF32Ub, hs);
                    AscendC::PipeBarrier<PIPE_V>();
                    sumSq += ReduceSumStripF32(sumUb, tmpRedUb, sqUb, hs);
                }
                const float invRms = ComputeInvRmsF32(sumSq, invH, eps, meanSmallUb, onesSmallUb, invSmallUb);
                for (uint32_t h0 = 0U; h0 < H; h0 += HC20_V0_STRIP_H) {
                    const uint32_t hs = (H - h0 < HC20_V0_STRIP_H) ? (H - h0) : HC20_V0_STRIP_H;
                    AscendC::DataCopy(xInUb, xGm[rowBase + colBase + h0], hs);
                    if (hasGamma != 0U) {
                        AscendC::DataCopy(gammaUb, gammaGm[colBase + h0], hs);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(xF32Ub, xInUb, AscendC::RoundMode::CAST_NONE, hs);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(xF32Ub, xF32Ub, invRms, hs);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (hasGamma != 0U) {
                        AscendC::Adds(gammaUb, gammaUb, 1.0f, hs);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(xF32Ub, xF32Ub, gammaUb, hs);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Cast(out16Ub, xF32Ub, AscendC::RoundMode::CAST_NONE, hs);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const AscendC::DataCopyParams stripToNz{static_cast<uint16_t>(hs / 16U), 1U, 0U, nzDstStride};
                    AscendC::DataCopy(wsXnormCore[static_cast<uint64_t>(colBase + h0) * mPad + m * 16U],
                                      out16Ub, stripToNz);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

    // Explicitly zero padded rows [mActual, mPad) in wsXnormCore so Cube A never sees dirty workspace.
    if (mActual < mPad) {
        const uint32_t padRows = mPad - mActual; // 1..15
        const uint32_t chunkCols = 1024U;        // 64 fractals * <=15 padRows * 16 halfs <= 15360 halfs <= 32 KB
        VecZeroHalf(zeroPadUb, (chunkCols / 16U) * padRows * 16U);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t d0 = 0U; d0 < D; d0 += chunkCols) {
            const uint32_t dLen = (D - d0 < chunkCols) ? (D - d0) : chunkCols;
            const AscendC::DataCopyParams zeroStrip{
                static_cast<uint16_t>(dLen / 16U), static_cast<uint16_t>(padRows), 0U,
                static_cast<uint16_t>(mActual)};
            AscendC::DataCopy(wsXnormCore[static_cast<uint64_t>(d0) * mPad + mActual * 16U], zeroPadUb, zeroStrip);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// V1 (down): emits -SiLU(down_raw / C) in fp32 (exact Div), Cast(CAST_NONE) -> fp16 NZ.
// With z' = -down_raw/C (fl(a*(-c)) == -fl(a*c) bit-exactly), -SiLU(z) = z' / (1 + exp(z')), so the chain drops
// the separate negation pass. The downstream up GEMM (G2) consumes -SiLU and, being sign-symmetric in its fp32
// accumulation, produces -up directly. V2 can therefore compute sigmoid(up)*xNorm as xNorm/(1+exp(-up)) with
// Exp fed straight from the GEMM output (no full-width Muls(-1) pass over the V2 tile).
__aicore__ inline void RunV1Silu(
    const AscendC::LocalTensor<half>& out16Ub, const AscendC::LocalTensor<float>& rawF32Ub,
    const AscendC::LocalTensor<float>& tmp1Ub, const AscendC::LocalTensor<float>& tmp2Ub,
    uint32_t mActual, uint32_t mPad, uint32_t nPad, float invC)
{
    ZeroPaddedRowsF32Nz(rawF32Ub, mActual, mPad, nPad);
    const uint32_t total = mPad * nPad; // <= 64 * 128 = 8192
    AscendC::Muls(tmp1Ub, rawF32Ub, -invC, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp2Ub, tmp1Ub, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp2Ub, tmp2Ub, 1.0f, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(tmp1Ub, tmp1Ub, tmp2Ub, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out16Ub, tmp1Ub, AscendC::RoundMode::CAST_NONE, total);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// One-shot initialization of byte-offset gather table for packing [mActual, C] from NZ [1, mPad, 16].
__aicore__ inline void InitInjectGatherOffsets(const AscendC::LocalTensor<uint32_t>& gatherOffUb,
                                               uint32_t maxRows, uint32_t C)
{
    const uint32_t total = maxRows * C;
    const uint32_t aligned = HcArch20Common::AlignUpU32(total, 16U);
    for (uint32_t m = 0U; m < maxRows; ++m) {
        for (uint32_t c = 0U; c < C; ++c) {
            gatherOffUb.SetValue(m * C + c, (m * 16U + c) * 2U);
        }
    }
    for (uint32_t i = total; i < aligned; ++i) {
        gatherOffUb.SetValue(i, 0U);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    // Touch UB via vector op after scalar SetValue (dav-m200 UB visibility guard).
    AscendC::LocalTensor<int32_t> offI32 = gatherOffUb.ReinterpretCast<int32_t>();
    AscendC::Adds(offI32, offI32, 0, aligned);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// V1 (inject): 2 / (1 + exp(-gate_raw / C)) in fp32 (exact Div), Cast(CAST_NONE) -> fp16,
// vector Gather pack to [mActual, C], aligned DataCopy + single-writer uint16_t tail.
__aicore__ inline void RunV1Inject(
    const AscendC::GlobalTensor<half>& injectGm, const AscendC::LocalTensor<float>& accG3Ub,
    const AscendC::LocalTensor<float>& tmp1Ub, const AscendC::LocalTensor<float>& tmp2Ub,
    const AscendC::LocalTensor<float>& twosUb, const AscendC::LocalTensor<half>& injectNzHalfUb,
    const AscendC::LocalTensor<half>& injectPackedUb, const AscendC::LocalTensor<uint32_t>& gatherOffUb,
    uint32_t mWaveStart, uint32_t mActual, uint32_t mPad, uint32_t C, float invC)
{
    ZeroPaddedRowsF32Nz(accG3Ub, mActual, mPad, 16U);
    const uint32_t totalNz = mPad * 16U; // <= 1024
    AscendC::Muls(tmp1Ub, accG3Ub, -invC, totalNz);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp1Ub, tmp1Ub, totalNz);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp1Ub, tmp1Ub, 1.0f, totalNz);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(twosUb, 2.0f, totalNz);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(tmp2Ub, twosUb, tmp1Ub, totalNz);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(injectNzHalfUb, tmp2Ub, AscendC::RoundMode::CAST_NONE, totalNz);
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint32_t totalElems = mActual * C;
    AscendC::Gather(injectPackedUb, injectNzHalfUb, gatherOffUb, 0U, totalElems);
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint64_t gmBase = static_cast<uint64_t>(mWaveStart) * C;
    const uint32_t alignedElems = (totalElems / 16U) * 16U;
    const uint32_t tailElems = totalElems - alignedElems;
    if (alignedElems > 0U) {
        AscendC::DataCopy(injectGm[gmBase], injectPackedUb, alignedElems);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (tailElems > 0U) {
        // Isolated 32B-aligned address owned exclusively by the single last active core.
        AscendC::GlobalTensor<uint16_t> tailGm;
        tailGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint16_t*>(const_cast<__gm__ half*>(injectGm.GetPhyAddr())) + gmBase + alignedElems,
            tailElems);
        AscendC::LocalTensor<uint16_t> packedU16 = injectPackedUb.ReinterpretCast<uint16_t>();
        for (uint32_t i = 0U; i < tailElems; ++i) {
            tailGm.SetValue(i, packedU16.GetValue(alignedElems + i));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCacheCleanAndInvalid<uint16_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(tailGm);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// V2 per-channel step: mixAcc += sigmoid(up) * xNorm in NZ layout [hActual/16, mPad, 16].
// Processes in <= 4096-float chunks so hTile=128 (up to 8192 floats) stays within UB budget.
__aicore__ inline void RunV2SigmoidMixChannel(
    const AscendC::LocalTensor<float>& mixAccUb, const AscendC::LocalTensor<float>& upF32Ub,
    const AscendC::LocalTensor<half>& xn16Ub, const AscendC::LocalTensor<float>& xnF32Ub,
    const AscendC::LocalTensor<float>& onesUb, const AscendC::LocalTensor<float>& tmpUb,
    const AscendC::GlobalTensor<half>& wsXnormCore, uint32_t d0, uint32_t mActual, uint32_t mPad, uint32_t hActual,
    bool isFirstChannel)
{
    ZeroPaddedRowsF32Nz(upF32Ub, mActual, mPad, hActual);
    const uint32_t total = mPad * hActual; // <= 64 * 128 = 8192
    const uint64_t wsBase = static_cast<uint64_t>(d0) * mPad;
    uint32_t off = 0U;
    while (off < total) {
        const uint32_t chunk = (total - off < 4096U) ? (total - off) : 4096U;
        AscendC::DataCopy(xn16Ub, wsXnormCore[wsBase + off], chunk);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(xnF32Ub, xn16Ub, AscendC::RoundMode::CAST_NONE, chunk);
        AscendC::PipeBarrier<PIPE_V>();
        // upF32Ub already carries -up (V1 emits -SiLU, G2 is sign-symmetric): exp(-up) is direct.
        AscendC::Exp(tmpUb, upF32Ub[off], chunk);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpUb, tmpUb, 1.0f, chunk);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(tmpUb, onesUb, tmpUb, chunk);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpUb, tmpUb, xnF32Ub, chunk);
        AscendC::PipeBarrier<PIPE_V>();
        if (isFirstChannel) {
            AscendC::Adds(mixAccUb[off], tmpUb, 0.0f, chunk);
        } else {
            AscendC::Add(mixAccUb[off], mixAccUb[off], tmpUb, chunk);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        off += chunk;
    }
}

// V2 finalize: scale mixAcc by 1/C, Cast(CAST_NONE) -> fp16, strided NZ->ND store to mixedGm.
__aicore__ inline void RunV2StoreMixed(
    const AscendC::GlobalTensor<half>& mixedGm, const AscendC::LocalTensor<float>& mixAccUb,
    const AscendC::LocalTensor<half>& out16Ub, uint32_t mWaveStart, uint32_t mActual, uint32_t mPad,
    uint32_t h0, uint32_t hActual, uint32_t H, float invC)
{
    const uint32_t total = mPad * hActual;
    AscendC::Muls(mixAccUb, mixAccUb, invC, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out16Ub, mixAccUb, AscendC::RoundMode::CAST_NONE, total);
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint16_t dstStride = static_cast<uint16_t>((H - 16U) / 16U);
    const AscendC::DataCopyParams fracToRowMajor{static_cast<uint16_t>(mActual), 1U, 0U, dstStride};
    const uint32_t nFracs = hActual / 16U;
    for (uint32_t f = 0U; f < nFracs; ++f) {
        AscendC::DataCopy(mixedGm[static_cast<uint64_t>(mWaveStart) * H + h0 + f * 16U],
                          out16Ub[f * mPad * 16U], fracToRowMajor);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Path B Decode Fast Sub-mode V0 (M <= 4, M*D*2 <= 64 KB, H <= 2048):
// Replicated on all 8 cores. Loads full x[M, D] into UB xNormAllUb and normalizes in-place (0 GM writes, 0 barrier).
__aicore__ inline void RunV0DecodeUbDirect(
    const AscendC::GlobalTensor<half>& xGm, const AscendC::GlobalTensor<float>& gammaGm,
    const AscendC::LocalTensor<half>& xNormAllUb, const AscendC::LocalTensor<float>& xF32Ub,
    const AscendC::LocalTensor<float>& sqUb, const AscendC::LocalTensor<float>& gammaUb,
    const AscendC::LocalTensor<float>& tmpRedUb, const AscendC::LocalTensor<float>& sumUb,
    const AscendC::LocalTensor<float>& onesSmallUb, const AscendC::LocalTensor<float>& invSmallUb,
    uint32_t M, uint32_t D, uint32_t H, uint32_t C, float eps, uint32_t hasGamma, bool loadAllGammaOnce)
{
    const float invH = 1.0f / static_cast<float>(static_cast<int32_t>(H));
    AscendC::Duplicate(onesSmallUb, 1.0f, 8U);
    AscendC::Duplicate(sumUb, 1.0f, 8U);
    AscendC::DataCopy(xNormAllUb, xGm[0], M * D);
    if (hasGamma != 0U && loadAllGammaOnce) {
        AscendC::DataCopy(gammaUb, gammaGm[0], D);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t ch = 0U; ch < C; ++ch) {
        const uint32_t colBase = ch * H;
        AscendC::LocalTensor<float> gammaChUb = loadAllGammaOnce ? gammaUb[colBase] : gammaUb;
        if (hasGamma != 0U) {
            if (!loadAllGammaOnce) {
                AscendC::DataCopy(gammaChUb, gammaGm[colBase], H);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::Adds(gammaChUb, gammaChUb, 1.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t m = 0U; m < M; ++m) {
            const uint32_t off = m * D + colBase;
            AscendC::Cast(xF32Ub, xNormAllUb[off], AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sqUb, xF32Ub, xF32Ub, H);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceSumStripToUbF32(sumUb, tmpRedUb, sqUb, H);
            const float invRms = FinishInvRmsFromUbF32(sumUb, invH, eps, onesSmallUb, invSmallUb);
            AscendC::Muls(xF32Ub, xF32Ub, invRms, H);
            AscendC::PipeBarrier<PIPE_V>();
            if (hasGamma != 0U) {
                AscendC::Mul(xF32Ub, xF32Ub, gammaChUb, H);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(xNormAllUb[off], xF32Ub, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void CalcV0Batch4(
    uint32_t curP, uint32_t chEnd, uint32_t chBase, uint32_t mSuperActual, uint32_t mTile,
    uint32_t& mInSuperOut, uint32_t& wOut, uint32_t& mInWaveOut, uint32_t& mPadOut, uint32_t& rowsOut)
{
    mInSuperOut = curP - chBase;
    wOut = mInSuperOut / mTile;
    mInWaveOut = mInSuperOut % mTile;
    const uint32_t mWaveActual =
        (mSuperActual - wOut * mTile < mTile) ? (mSuperActual - wOut * mTile) : mTile;
    mPadOut = HcArch20Common::AlignUpU32(mWaveActual, 16U);
    const uint32_t maxInWave = mWaveActual - mInWaveOut;
    const uint32_t remInCh = chEnd - curP;
    uint32_t r = (maxInWave < remInCh) ? maxInWave : remInCh;
    if (r > 4U) {
        r = 4U;
    }
    rowsOut = r;
}

__aicore__ inline void LoadV0BatchX(
    const AscendC::LocalTensor<half>& dstUb, const AscendC::GlobalTensor<half>& xGm,
    uint32_t mSuperStart, uint32_t mInSuper, uint32_t colBase, uint32_t rows,
    uint32_t D, uint32_t H, uint16_t hFracs16, uint16_t xRowStride)
{
    const uint64_t xOff = static_cast<uint64_t>(mSuperStart + mInSuper) * D + colBase;
    if (rows == 1U) {
        AscendC::DataCopy(dstUb, xGm[xOff], H);
    } else {
        const AscendC::DataCopyParams xLoad{static_cast<uint16_t>(rows), hFracs16, xRowStride, 0U};
        AscendC::DataCopy(dstUb, xGm[xOff], xLoad);
    }
}

// Path B Collaborative V0 across 8 cores for a super-wave of mSuperActual rows (waves of mTile).
// Splits (ch, mInSuper) pairs contiguously so gamma is cached per channel and all GM writes are 32B-disjoint.
// Fast 4-row batched + MTE2/PIPE_V/MTE3 pipelined path for H <= 2048 && H % 512 == 0 (incl. Qwen4 H=2048);
// clean 1-row fallback for non-512-multiple H <= 2048 and 2-pass strip path for H > 2048.
// Also divides last-wave pad-row zeroing across all 8 cores.
__aicore__ inline void RunV0Collaborative(
    AscendC::TPipe* pipe, const AscendC::GlobalTensor<half>& xGm, const AscendC::GlobalTensor<float>& gammaGm,
    const AscendC::GlobalTensor<half>& wsXnormBase, const AscendC::LocalTensor<float>& arenaF,
    uint32_t coreId, uint32_t mSuperStart, uint32_t mSuperActual, uint32_t mTile, uint64_t xnormWaveStrideElems,
    uint32_t D, uint32_t H, uint32_t C, float eps, uint32_t hasGamma)
{
    const float invH = 1.0f / static_cast<float>(static_cast<int32_t>(H));
    const uint32_t totalPairs = mSuperActual * C;
    const uint32_t basePairs = totalPairs / HcArch20Common::HC20_MAX_CORES;
    const uint32_t extraPairs = totalPairs % HcArch20Common::HC20_MAX_CORES;
    const uint32_t pairStart = coreId * basePairs + ((coreId < extraPairs) ? coreId : extraPairs);
    const uint32_t pairCount = basePairs + ((coreId < extraPairs) ? 1U : 0U);
    const uint32_t pairEnd = pairStart + pairCount;

    if (H <= HC20_V0_ONEPASS_MAX_H && (H % 512U == 0U)) {
        // Fast 4-row batched + triple-pipelined (MTE2 || PIPE_V || MTE3) path.
        // UB budget: xIn[2x16KB] + xF32[32KB] + sq[32KB] + gamma[8KB] + outNz[2x16KB] + red[2KB] = 138 KB <= 160 KB.
        const AscendC::LocalTensor<half> xInSlots[2] = {
            arenaF[0].ReinterpretCast<half>(), arenaF[4096].ReinterpretCast<half>()};
        const AscendC::LocalTensor<float> xF32Ub = arenaF[8192];
        const AscendC::LocalTensor<float> sqUb = arenaF[16384];
        const AscendC::LocalTensor<float> gammaUb = arenaF[24576];
        const AscendC::LocalTensor<half> outNzSlots[2] = {
            arenaF[26624].ReinterpretCast<half>(), arenaF[30720].ReinterpretCast<half>()};
        const AscendC::LocalTensor<float> tmpRedUb = arenaF[34816];
        const AscendC::LocalTensor<float> sumVecUb = arenaF[35072];
        const AscendC::LocalTensor<float> onesSmallUb = arenaF[35136];
        const AscendC::LocalTensor<float> invSmallUb = arenaF[35168];

        AscendC::Duplicate(onesSmallUb, 1.0f, 8U);
        AscendC::Duplicate(sumVecUb, 1.0f, 8U);
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint16_t hFracs16 = static_cast<uint16_t>(H / 16U);
        const uint8_t hFracs8 = static_cast<uint8_t>(H / 16U);
        const uint16_t xRowStride = static_cast<uint16_t>((D - H) / 16U);
        const int32_t repsPerRow = static_cast<int32_t>(H / 64U); // multiple of 8 (8, 16, 24, 32)
        const uint8_t lvl2SrcRepStride = static_cast<uint8_t>(repsPerRow / 8);

        const AscendC::TEventID evM2V[2] = {pipe->AllocEventID<AscendC::HardEvent::MTE2_V>(),
                                   pipe->AllocEventID<AscendC::HardEvent::MTE2_V>()};
        const AscendC::TEventID evVM2[2] = {pipe->AllocEventID<AscendC::HardEvent::V_MTE2>(),
                                   pipe->AllocEventID<AscendC::HardEvent::V_MTE2>()};
        const AscendC::TEventID evVM3[2] = {pipe->AllocEventID<AscendC::HardEvent::V_MTE3>(),
                                   pipe->AllocEventID<AscendC::HardEvent::V_MTE3>()};
        const AscendC::TEventID evM3V[2] = {pipe->AllocEventID<AscendC::HardEvent::MTE3_V>(),
                                   pipe->AllocEventID<AscendC::HardEvent::MTE3_V>()};
        const AscendC::TEventID evVS = pipe->AllocEventID<AscendC::HardEvent::V_S>();
        const AscendC::TEventID evSV = pipe->AllocEventID<AscendC::HardEvent::S_V>();

        for (uint32_t p = pairStart; p < pairEnd;) {
            const uint32_t ch = p / mSuperActual;
            const uint32_t chBase = ch * mSuperActual;
            uint32_t chEnd = chBase + mSuperActual;
            if (chEnd > pairEnd) {
                chEnd = pairEnd;
            }
            const uint32_t colBase = ch * H;

            if (hasGamma != 0U) {
                AscendC::DataCopy(gammaUb, gammaGm[colBase], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Adds(gammaUb, gammaUb, 1.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
            }

            uint32_t curM = 0U, curW = 0U, curMInW = 0U, curMPad = 0U, curRows = 0U;
            CalcV0Batch4(p, chEnd, chBase, mSuperActual, mTile, curM, curW, curMInW, curMPad, curRows);

            // Prefetch batch 0 into slot 0
            LoadV0BatchX(xInSlots[0], xGm, mSuperStart, curM, colBase, curRows, D, H, hFracs16, xRowStride);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V[0]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVM2[1]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[0]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[1]);

            uint32_t curP = p;
            uint32_t slot = 0U;
            while (curP < chEnd) {
                const uint32_t nextP = curP + curRows;
                const uint32_t nextSlot = slot ^ 1U;
                uint32_t nextM = 0U, nextW = 0U, nextMInW = 0U, nextMPad = 0U, nextRows = 0U;
                if (nextP < chEnd) {
                    CalcV0Batch4(nextP, chEnd, chBase, mSuperActual, mTile, nextM, nextW, nextMInW, nextMPad, nextRows);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[nextSlot]);
                    LoadV0BatchX(xInSlots[nextSlot], xGm, mSuperStart, nextM, colBase, nextRows, D, H, hFracs16, xRowStride);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V[nextSlot]);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2V[slot]);
                const uint32_t batchElems = curRows * H; // <= 4 * 2048 = 8192
                AscendC::Cast(xF32Ub, xInSlots[slot], AscendC::RoundMode::CAST_NONE, batchElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sqUb, xF32Ub, xF32Ub, batchElems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(tmpRedUb, sqUb, 64, static_cast<int32_t>(curRows) * repsPerRow, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(sumVecUb, tmpRedUb, repsPerRow, static_cast<int32_t>(curRows),
                                        1, 1, lvl2SrcRepStride);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(sumVecUb, sumVecUb, invH, 8U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(sumVecUb, sumVecUb, eps, 8U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sqrt(sumVecUb, sumVecUb, 8U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(invSmallUb, onesSmallUb, sumVecUb, 8U);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS);

                float invVals[4];
                for (uint32_t r = 0U; r < curRows; ++r) {
                    invVals[r] = invSmallUb.GetValue(r);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV);

                for (uint32_t r = 0U; r < curRows; ++r) {
                    AscendC::Muls(xF32Ub[r * H], xF32Ub[r * H], invVals[r], H);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if (hasGamma != 0U) {
                    for (uint32_t r = 0U; r < curRows; ++r) {
                        AscendC::Mul(xF32Ub[r * H], xF32Ub[r * H], gammaUb, H);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(xInSlots[slot], xF32Ub, AscendC::RoundMode::CAST_NONE, batchElems);
                AscendC::PipeBarrier<PIPE_V>();

                // Block-strided repack [curRows, H] -> [H/16, curRows, 16] in UB at full vector width:
                // one repeat moves 8 fracs (128 halfs = 8 32B blocks) of one row. Source blocks are contiguous
                // (srcBlkStride=1), destination blocks are spaced curRows 32B blocks (dstBlkStride=curRows);
                // repeats advance 8 fracs (srcRepStride=8, dstRepStride=8*curRows). Fast path guarantees
                // H % 512 == 0 so hFracs % 8 == 0; this cuts transpose repeats 8x vs the mask=16 loop.
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[slot]);
                const AscendC::UnaryRepeatParams rowToNzWide(
                    static_cast<uint16_t>(curRows), 1U, static_cast<uint8_t>(8U * curRows), 8U);
                const uint8_t hFracGroups = static_cast<uint8_t>(hFracs8 / 8U);
                for (uint32_t r = 0U; r < curRows; ++r) {
                    AscendC::Adds(outNzSlots[slot][r * 16U], xInSlots[slot][r * H], static_cast<half>(0.0f),
                                  128ULL, hFracGroups, rowToNzWide);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVM2[slot]);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVM3[slot]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVM3[slot]);

                const AscendC::DataCopyParams burstToNz{
                    hFracs16, static_cast<uint16_t>(curRows), 0U, static_cast<uint16_t>(curMPad - curRows)};
                const uint64_t dstOff =
                    static_cast<uint64_t>(curW) * xnormWaveStrideElems +
                    static_cast<uint64_t>(colBase) * curMPad + curMInW * 16U;
                AscendC::DataCopy(wsXnormBase[dstOff], outNzSlots[slot], burstToNz);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[slot]);

                curP = nextP;
                curM = nextM;
                curW = nextW;
                curMInW = nextMInW;
                curMPad = nextMPad;
                curRows = nextRows;
                slot = nextSlot;
            }

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[1]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[1]);
            AscendC::PipeBarrier<PIPE_ALL>();
            p = chEnd;
        }

        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVM2[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVM2[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[0]);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[1]);
        pipe->ReleaseEventID<AscendC::HardEvent::V_S>(evVS);
        pipe->ReleaseEventID<AscendC::HardEvent::S_V>(evSV);
    } else if (H <= HC20_V0_ONEPASS_MAX_H) {
        // General 1-pass path for non-512-multiple H <= 2048 (e.g., H = 144, 192, 256).
        AscendC::LocalTensor<half> xInUb = arenaF[0].ReinterpretCast<half>();
        AscendC::LocalTensor<float> xF32Ub = arenaF[1024];
        AscendC::LocalTensor<float> sqUb = arenaF[3072];
        AscendC::LocalTensor<float> gammaUb = arenaF[5120];
        AscendC::LocalTensor<half> out16Ub = arenaF[7168].ReinterpretCast<half>();
        AscendC::LocalTensor<float> tmpRedUb = arenaF[16384];
        AscendC::LocalTensor<float> sumUb = arenaF[16640];
        AscendC::LocalTensor<float> onesSmallUb = arenaF[16704];
        AscendC::LocalTensor<float> invSmallUb = arenaF[16832];

        AscendC::Duplicate(onesSmallUb, 1.0f, 8U);
        AscendC::Duplicate(sumUb, 1.0f, 8U);
        AscendC::PipeBarrier<PIPE_ALL>();

        uint32_t loadedCh = 0xFFFFFFFFU;
        for (uint32_t p = pairStart; p < pairEnd; ++p) {
            const uint32_t ch = p / mSuperActual;
            const uint32_t mInSuper = p % mSuperActual;
            const uint32_t colBase = ch * H;
            if (hasGamma != 0U && ch != loadedCh) {
                AscendC::DataCopy(gammaUb, gammaGm[colBase], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Adds(gammaUb, gammaUb, 1.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                loadedCh = ch;
            }
            const uint32_t w = mInSuper / mTile;
            const uint32_t mInWave = mInSuper % mTile;
            const uint32_t mWaveActual =
                (mSuperActual - w * mTile < mTile) ? (mSuperActual - w * mTile) : mTile;
            const uint32_t mPad = HcArch20Common::AlignUpU32(mWaveActual, 16U);
            const uint64_t xOff = static_cast<uint64_t>(mSuperStart + mInSuper) * D + colBase;
            AscendC::DataCopy(xInUb, xGm[xOff], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(xF32Ub, xInUb, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sqUb, xF32Ub, xF32Ub, H);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceSumStripToUbF32(sumUb, tmpRedUb, sqUb, H);
            const float invRms = FinishInvRmsFromUbF32(sumUb, invH, eps, onesSmallUb, invSmallUb);
            AscendC::Muls(xF32Ub, xF32Ub, invRms, H);
            AscendC::PipeBarrier<PIPE_V>();
            if (hasGamma != 0U) {
                AscendC::Mul(xF32Ub, xF32Ub, gammaUb, H);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(out16Ub, xF32Ub, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_ALL>();
            const AscendC::DataCopyParams rowToNz{
                static_cast<uint16_t>(H / 16U), 1U, 0U, static_cast<uint16_t>(mPad - 1U)};
            const uint64_t dstOff =
                static_cast<uint64_t>(w) * xnormWaveStrideElems + static_cast<uint64_t>(colBase) * mPad + mInWave * 16U;
            AscendC::DataCopy(wsXnormBase[dstOff], out16Ub, rowToNz);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    } else {
        // General 2-pass strip path for H > 2048.
        AscendC::LocalTensor<half> xInUb = arenaF[0].ReinterpretCast<half>();
        AscendC::LocalTensor<float> xF32Ub = arenaF[1024];
        AscendC::LocalTensor<float> sqUb = arenaF[3072];
        AscendC::LocalTensor<float> gammaUb = arenaF[5120];
        AscendC::LocalTensor<half> out16Ub = arenaF[7168].ReinterpretCast<half>();
        AscendC::LocalTensor<float> tmpRedUb = arenaF[16384];
        AscendC::LocalTensor<float> sumUb = arenaF[16640];
        AscendC::LocalTensor<float> onesSmallUb = arenaF[16704];
        AscendC::LocalTensor<float> meanSmallUb = arenaF[16768];
        AscendC::LocalTensor<float> invSmallUb = arenaF[16832];

        AscendC::Duplicate(onesSmallUb, 1.0f, 8U);
        AscendC::Duplicate(sumUb, 1.0f, 8U);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t p = pairStart; p < pairEnd; ++p) {
            const uint32_t ch = p / mSuperActual;
            const uint32_t mInSuper = p % mSuperActual;
            const uint32_t colBase = ch * H;
            const uint32_t w = mInSuper / mTile;
            const uint32_t mInWave = mInSuper % mTile;
            const uint32_t mWaveActual =
                (mSuperActual - w * mTile < mTile) ? (mSuperActual - w * mTile) : mTile;
            const uint32_t mPad = HcArch20Common::AlignUpU32(mWaveActual, 16U);
            const uint64_t rowBase = static_cast<uint64_t>(mSuperStart + mInSuper) * D;
            const uint64_t waveBase = static_cast<uint64_t>(w) * xnormWaveStrideElems;
            const uint16_t nzDstStride = static_cast<uint16_t>(mPad - 1U);

            float sumSq = 0.0f;
            for (uint32_t h0 = 0U; h0 < H; h0 += HC20_V0_STRIP_H) {
                const uint32_t hs = (H - h0 < HC20_V0_STRIP_H) ? (H - h0) : HC20_V0_STRIP_H;
                AscendC::DataCopy(xInUb, xGm[rowBase + colBase + h0], hs);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(xF32Ub, xInUb, AscendC::RoundMode::CAST_NONE, hs);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sqUb, xF32Ub, xF32Ub, hs);
                AscendC::PipeBarrier<PIPE_V>();
                sumSq += ReduceSumStripF32(sumUb, tmpRedUb, sqUb, hs);
            }
            const float invRms = ComputeInvRmsF32(sumSq, invH, eps, meanSmallUb, onesSmallUb, invSmallUb);
            for (uint32_t h0 = 0U; h0 < H; h0 += HC20_V0_STRIP_H) {
                const uint32_t hs = (H - h0 < HC20_V0_STRIP_H) ? (H - h0) : HC20_V0_STRIP_H;
                AscendC::DataCopy(xInUb, xGm[rowBase + colBase + h0], hs);
                if (hasGamma != 0U) {
                    AscendC::DataCopy(gammaUb, gammaGm[colBase + h0], hs);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(xF32Ub, xInUb, AscendC::RoundMode::CAST_NONE, hs);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(xF32Ub, xF32Ub, invRms, hs);
                AscendC::PipeBarrier<PIPE_V>();
                if (hasGamma != 0U) {
                    AscendC::Adds(gammaUb, gammaUb, 1.0f, hs);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(xF32Ub, xF32Ub, gammaUb, hs);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(out16Ub, xF32Ub, AscendC::RoundMode::CAST_NONE, hs);
                AscendC::PipeBarrier<PIPE_ALL>();
                const AscendC::DataCopyParams stripToNz{static_cast<uint16_t>(hs / 16U), 1U, 0U, nzDstStride};
                AscendC::DataCopy(wsXnormBase[waveBase + static_cast<uint64_t>(colBase + h0) * mPad + mInWave * 16U],
                                  out16Ub, stripToNz);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // Parallel pad-row zeroing of the last partial wave (if any) across all 8 cores.
    const uint32_t numWaves = (mSuperActual + mTile - 1U) / mTile;
    const uint32_t lastW = numWaves - 1U;
    const uint32_t mLastActual = mSuperActual - lastW * mTile;
    const uint32_t mLastPad = HcArch20Common::AlignUpU32(mLastActual, 16U);
    if (mLastActual < mLastPad) {
        uint32_t dStart = 0U;
        uint32_t dLen = 0U;
        HcArch20Common::Partition16(D, coreId, HcArch20Common::HC20_MAX_CORES, dStart, dLen);
        if (dLen > 0U) {
            AscendC::LocalTensor<half> zeroPadUb = arenaF[0].ReinterpretCast<half>();
            const uint32_t padRows = mLastPad - mLastActual; // 1..15
            const uint32_t chunkCols = 1024U;
            const uint32_t initCols = (dLen < chunkCols) ? dLen : chunkCols;
            VecZeroHalf(zeroPadUb, (initCols / 16U) * padRows * 16U);
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint64_t lastWaveBase = static_cast<uint64_t>(lastW) * xnormWaveStrideElems;
            for (uint32_t off = 0U; off < dLen; off += chunkCols) {
                const uint32_t curCols = (dLen - off < chunkCols) ? (dLen - off) : chunkCols;
                const AscendC::DataCopyParams zeroStrip{
                    static_cast<uint16_t>(curCols / 16U), static_cast<uint16_t>(padRows), 0U,
                    static_cast<uint16_t>(mLastActual)};
                AscendC::DataCopy(
                    wsXnormBase[lastWaveBase + static_cast<uint64_t>(dStart + off) * mLastPad + mLastActual * 16U],
                    zeroPadUb, zeroStrip);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// Path B Batched V2 per-channel step (default / fallback variant, exact fp32 Div(xNorm, 1+exp(-up))).
// Single-pass <= 8192 floats, zero VecCopyF32. Caller guarantees xn16Ub already holds
// wsXnormWave[d0*mPad .. +mPad*hActual] and cUb holds Cube G2 output on PIPE_V.
// Zero PIPE_ALL barriers so MTE2 prefetch and MTE3 stores overlap fully.
__aicore__ inline void RunV2SigmoidMixChannelDirectF32(
    const AscendC::LocalTensor<float>& mixAccUb, const AscendC::LocalTensor<float>& cUb,
    const AscendC::LocalTensor<half>& xn16Ub, const AscendC::LocalTensor<float>& xnF32Ub,
    const AscendC::LocalTensor<float>& tmpUb, uint32_t mActual, uint32_t mPad, uint32_t hActual,
    bool isFirstChannel, AscendC::TEventID evVMte2)
{
    const uint32_t total = mPad * hActual; // <= 64 * 128 = 8192 (128 repeats <= 255)
    AscendC::Cast(xnF32Ub, xn16Ub, AscendC::RoundMode::CAST_NONE, total);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMte2); // xn16Ub is now free for next tile's MTE2 prefetch!
    // cUb already carries -up (V1 emits -SiLU, G2 accumulation is sign-symmetric): exp(-up) is direct.
    AscendC::Exp(tmpUb, cUb, total);
    AscendC::PipeBarrier<PIPE_V>();
    if (mActual < mPad) {
        ZeroPaddedRowsF32Nz(tmpUb, mActual, mPad, hActual);
    }
    AscendC::Adds(tmpUb, tmpUb, 1.0f, total);
    AscendC::PipeBarrier<PIPE_V>();
    if (isFirstChannel) {
        AscendC::Div(mixAccUb, xnF32Ub, tmpUb, total);
    } else {
        AscendC::Div(tmpUb, xnF32Ub, tmpUb, total);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(mixAccUb, mixAccUb, tmpUb, total);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Path B Batched V2 per-channel step (large-M / prefill specialized variant, half-precision nonlinearity
// with FMA-refined reciprocal + mixed vmla).
// cUb (-up, fp32 NZ) is cast to fp16, upper-clamped (prevents exp overflow), exponentiated with half vexp and
// incremented to a = 1 + exp(-up) in half. The half vrec approximation is then refined to a near correctly
// rounded fp16 reciprocal using two fused vmadd steps:
//   1) res = 1 - a*r0        (FusedMulAdd, small result keeps full half relative accuracy)
//   2) r   = r0*res + r0      (FusedMulAdd, single rounding)
// Finally xNorm (already fp16) is multiplied and accumulated straight into the fp32 mixAcc via mixed vmla
// (MulAddDst<float, half>: half*half -> fp32). This removes the fp32 Cast(xNorm), fp32 Exp, fp32 Adds and
// fp32 Div/Add passes; one Counter mask setup covers the whole half chain.
// Caller guarantees xn16Ub holds wsXnormWave[d0*mPad .. +mPad*hActual], onesHalfUb is filled with 1.0h,
// and cUb holds Cube G2 output on PIPE_V. Zero PIPE_ALL barriers so MTE2 prefetch and MTE3 stores overlap.
__aicore__ inline void RunV2SigmoidMixChannelDirectHalf(
    const AscendC::LocalTensor<float>& mixAccUb, const AscendC::LocalTensor<float>& cUb,
    const AscendC::LocalTensor<half>& xn16Ub, const AscendC::LocalTensor<half>& upHalfUb,
    const AscendC::LocalTensor<half>& expHalfUb, const AscendC::LocalTensor<half>& sigHalfUb,
    const AscendC::LocalTensor<half>& onesHalfUb,
    uint32_t mActual, uint32_t mPad, uint32_t hActual, bool isFirstChannel, AscendC::TEventID evVMte2)
{
    const uint32_t total = mPad * hActual; // <= 8192 elements
    if (isFirstChannel) {
        AscendC::Duplicate(mixAccUb, 0.0f, total);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::UnaryRepeatParams castParams; // fp32 -> fp16 halves the destination repeat stride (4 blocks)
    castParams.dstRepStride /= AscendC::HALF_FACTOR;
    const AscendC::UnaryRepeatParams unaryParams;
    const AscendC::BinaryRepeatParams halfBinParams;
    AscendC::BinaryRepeatParams mlaParams;
    mlaParams.src0RepStride = AscendC::HALF_DEFAULT_REPEAT_STRIDE;
    mlaParams.src1RepStride = AscendC::HALF_DEFAULT_REPEAT_STRIDE;

    // P84 Counter mode: one mask setup for the entire chain, all ops emitted with isSetMask=false.
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<half, AscendC::MaskMode::COUNTER>(static_cast<int32_t>(total));

    AscendC::Cast<half, float, false>(upHalfUb, cUb, AscendC::RoundMode::CAST_NONE,
                                      AscendC::MASK_PLACEHOLDER, 1U, castParams);
    AscendC::PipeBarrier<PIPE_V>();
    // Upper clamp only: exp(11)=59874 stays finite (no Inf in FMA); exp(-large) underflows cleanly to 0.
    AscendC::Mins<half, false>(upHalfUb, upHalfUb, static_cast<half>(11.0f),
                               AscendC::MASK_PLACEHOLDER, 1U, unaryParams);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp<half, false>(expHalfUb, upHalfUb, AscendC::MASK_PLACEHOLDER, 1U, unaryParams);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds<half, false>(expHalfUb, expHalfUb, static_cast<half>(1.0f),
                               AscendC::MASK_PLACEHOLDER, 1U, unaryParams);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Reciprocal<half, false>(sigHalfUb, expHalfUb, AscendC::MASK_PLACEHOLDER, 1U, unaryParams);
    AscendC::PipeBarrier<PIPE_V>();
    // upHalfUb is dead after Exp and reused here as the refinement scratch.
    AscendC::Muls<half, false>(upHalfUb, sigHalfUb, static_cast<half>(-1.0f),
                               AscendC::MASK_PLACEHOLDER, 1U, unaryParams);
    AscendC::PipeBarrier<PIPE_V>();
    // res = a * (-r0) + 1 = 1 - a*r0  (single rounding, small magnitude)
    AscendC::FusedMulAdd<half, false>(upHalfUb, expHalfUb, onesHalfUb, AscendC::MASK_PLACEHOLDER, 1U,
                                      halfBinParams);
    AscendC::PipeBarrier<PIPE_V>();
    // r = r0 * res + r0  (single rounding back into fp16)
    AscendC::FusedMulAdd<half, false>(upHalfUb, sigHalfUb, sigHalfUb, AscendC::MASK_PLACEHOLDER, 1U,
                                      halfBinParams);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::MulAddDst<float, half, false>(mixAccUb, upHalfUb, xn16Ub, AscendC::MASK_PLACEHOLDER, 1U, mlaParams);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVMte2);
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
}

// Path B Batched V2 finalize: scale mixAcc by 1/C, Cast(CAST_NONE) -> outNzUb, transpose NZ -> row-major outRowUb
// on PIPE_V (<= 8 Adds calls), then emit ONE single burst DataCopy to mixedGm (256B bursts for hTile=128).
__aicore__ inline void RunV2StoreMixedPipelined(
    const AscendC::GlobalTensor<half>& mixedGm, const AscendC::LocalTensor<float>& mixAccUb,
    const AscendC::LocalTensor<half>& outNzUb, const AscendC::LocalTensor<half>& outRowUb,
    uint32_t mWaveStart, uint32_t mActual, uint32_t mPad, uint32_t h0, uint32_t hActual, uint32_t H, float invC,
    AscendC::TEventID evMte3V, AscendC::TEventID evVMte3)
{
    const uint32_t total = mPad * hActual;
    AscendC::Muls(mixAccUb, mixAccUb, invC, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(outNzUb, mixAccUb, AscendC::RoundMode::CAST_NONE, total);
    AscendC::PipeBarrier<PIPE_V>();

    // Wait for prior MTE3 store from outRowUb slot before overwriting it on PIPE_V.
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMte3V);
    const uint32_t hFracs = hActual / 16U;
    if ((hFracs % 8U) == 0U) {
        // Full-width NZ->row-major repack (hTile=128 => hFracs=8): one repeat moves 8 fracs (128 halfs) of one
        // row. Source fracs are mPad 32B-blocks apart (srcBlkStride=mPad), dst blocks are contiguous
        // (dstBlkStride=1); each repeat advances one row (srcRepStride=1, dstRepStride=hFracs).
        const AscendC::UnaryRepeatParams nzToRowWide(1U, static_cast<uint16_t>(mPad),
                                                     static_cast<uint8_t>(hFracs), 1U);
        for (uint32_t f0 = 0U; f0 < hFracs; f0 += 8U) {
            AscendC::Adds(outRowUb[f0 * 16U], outNzUb[f0 * mPad * 16U], static_cast<half>(0.0f),
                          128ULL, static_cast<uint8_t>(mActual), nzToRowWide);
        }
    } else {
        const AscendC::UnaryRepeatParams nzToRowParams(1U, 1U, static_cast<uint8_t>(hFracs), 1U);
        for (uint32_t f = 0U; f < hFracs; ++f) {
            AscendC::Adds(outRowUb[f * 16U], outNzUb[f * mPad * 16U], static_cast<half>(0.0f),
                          16ULL, static_cast<uint8_t>(mActual), nzToRowParams);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVMte3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVMte3);

    const uint64_t dstOff = static_cast<uint64_t>(mWaveStart) * H + h0;
    if (mActual == 1U || hActual == H) {
        AscendC::DataCopy(mixedGm[dstOff], outRowUb, mActual * hActual);
    } else {
        const AscendC::DataCopyParams burstStore{
            static_cast<uint16_t>(mActual), static_cast<uint16_t>(hFracs), 0U,
            static_cast<uint16_t>((H - hActual) / 16U)};
        AscendC::DataCopy(mixedGm[dstOff], outRowUb, burstStore);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMte3V);
}

// Path B Decode Fast Sub-mode V2 per-channel step (M <= 4):
// Unpacks valid rows [0..mActual) of cUb (NZ [hFracs, 16, 16]) to row-major [mActual, hActual] on PIPE_V,
// reads xNorm directly from UB xNormAllUb (0 GM reads), computes exact xNorm/(1+exp(-up)) on M*hActual <= 512 floats.
__aicore__ inline void RunV2DecodeUbDirectChannel(
    const AscendC::LocalTensor<float>& mixAccUb, const AscendC::LocalTensor<float>& cUb,
    const AscendC::LocalTensor<float>& upRowUb, const AscendC::LocalTensor<half>& xNormAllUb,
    const AscendC::LocalTensor<float>& xnF32Ub, const AscendC::LocalTensor<float>& tmpUb,
    uint32_t d0, uint32_t mActual, uint32_t hActual, uint32_t D, bool isFirstChannel)
{
    const uint8_t hFracs = static_cast<uint8_t>(hActual / 16U);
    const AscendC::UnaryRepeatParams nzToRowParams(1U, 1U, 2U, 32U);
    for (uint32_t m = 0U; m < mActual; ++m) {
        AscendC::Adds(upRowUb[m * hActual], cUb[m * 16U], 0.0f, 16ULL, hFracs, nzToRowParams);
        AscendC::Cast(xnF32Ub[m * hActual], xNormAllUb[static_cast<uint64_t>(m) * D + d0],
                      AscendC::RoundMode::CAST_NONE, hActual);
    }
    AscendC::PipeBarrier<PIPE_V>();

    const uint32_t total = mActual * hActual; // <= 4 * 128 = 512
    // upRowUb already carries -up (V1 emits -SiLU, G2 is sign-symmetric): exp(-up) is direct.
    AscendC::Exp(tmpUb, upRowUb, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmpUb, tmpUb, 1.0f, total);
    AscendC::PipeBarrier<PIPE_V>();
    if (isFirstChannel) {
        AscendC::Div(mixAccUb, xnF32Ub, tmpUb, total);
    } else {
        AscendC::Div(tmpUb, xnF32Ub, tmpUb, total);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(mixAccUb, mixAccUb, tmpUb, total);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Path B Decode Fast Sub-mode V2 finalize (row-major [mActual, hActual] -> mixedGm[:, hColStart..+hActual]).
__aicore__ inline void RunV2DecodeUbDirectStoreMixed(
    const AscendC::GlobalTensor<half>& mixedGm, const AscendC::LocalTensor<float>& mixAccUb,
    const AscendC::LocalTensor<half>& out16Ub, uint32_t mActual, uint32_t hColStart, uint32_t hActual, uint32_t H,
    float invC)
{
    const uint32_t total = mActual * hActual;
    AscendC::Muls(mixAccUb, mixAccUb, invC, total);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out16Ub, mixAccUb, AscendC::RoundMode::CAST_NONE, total);
    AscendC::PipeBarrier<PIPE_ALL>();

    if (mActual == 1U || hActual == H) {
        AscendC::DataCopy(mixedGm[hColStart], out16Ub, total);
    } else {
        const AscendC::DataCopyParams rowStore{
            static_cast<uint16_t>(mActual), static_cast<uint16_t>(hActual / 16U), 0U,
            static_cast<uint16_t>((H - hActual) / 16U)};
        AscendC::DataCopy(mixedGm[hColStart], out16Ub, rowStore);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace HcArch20

#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
#endif // TEXT_GATED_RESIDUAL_VECTOR_ARCH20_H
