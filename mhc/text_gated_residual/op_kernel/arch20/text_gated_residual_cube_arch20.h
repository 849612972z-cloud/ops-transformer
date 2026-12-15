/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_CUBE_ARCH20_H
#define TEXT_GATED_RESIDUAL_CUBE_ARCH20_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)

#include <cstdint>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "../text_gated_residual_tiling_data_arch20.h"
#include "text_gated_residual_vector_arch20.h"

namespace HcArch20 {

using HcArch20Matmul = AscendC::Matmul<
    AscendC::MatmulType<AscendC::TPosition::TSCM, CubeFormat::NZ, half, false>,
    AscendC::MatmulType<AscendC::TPosition::TSCM, CubeFormat::NZ, half, true>,
    AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::NZ, float>>;

static constexpr uint32_t HC20_L1_A_ELEMS =
    HcArch20Common::HC20_M_TILE_PATH_A * HcArch20Common::HC20_K_CHUNK_MAX;   // 64 * 1024 = 128 KB
static constexpr uint32_t HC20_L1_B_ELEMS =
    HcArch20Common::HC20_BASE_N * HcArch20Common::HC20_K_CHUNK_MAX;          // 128 * 1024 = 256 KB
static constexpr uint32_t HC20_PATH_B_L1_B_ELEMS =
    HcArch20Common::HC20_PATH_B_L1_B_BYTES / sizeof(half);                   // 262144 halfs = 512 KB
static constexpr uint32_t HC20_PATH_B_L1_GATE_OFF = HC20_PATH_B_L1_B_ELEMS;  // +512 KB offset for 1 K-chunk of w_gate
static constexpr uint32_t HC20_BSTAGE_HALF_ELEMS = 32U * 1024U;              // 64 KB UB staging buffer (2 x 32 KB ping-pong)
static constexpr uint32_t HC20_BSTAGE_SLOT_ELEMS = 16U * 1024U;              // 32 KB per ping-pong slot

class HcCubeEngine {
public:
    // Hard lifecycle rule on dav-m200: EXACTLY ONE REGIST_MATMUL_OBJ per core per launch,
    // and EXACTLY ONE Finish() (mm_.End()) at exit on ALL cores unconditionally (incl. idle cores).
    __aicore__ inline void Init(AscendC::TPipe* pipe, const TCubeTiling* mmTiling, uint32_t mTile,
                                uint32_t pathMode = HcArch20Common::HC20_PATH_A_MSPLIT)
    {
        pipe_ = pipe;
        mTile_ = mTile;
        a1SlotElems_ = mTile * HcArch20Common::HC20_K_CHUNK_MAX;
        const bool isPathB = (pathMode == HcArch20Common::HC20_PATH_B_NSPLIT);
        // Path B double-buffers a1Buf_ (2 * mTile * 1024 * 2 B <= 256 KB) for GM->L1 prefetch overlap;
        // total Path B L1 = <= 256 KB (A1) + 544 KB (B1+gate) = 800 KB <= 1024 KB.
        const uint32_t a1Bytes = (isPathB ? 2U : 1U) * a1SlotElems_ * sizeof(half);
        const uint32_t b1Bytes = isPathB
            ? (HcArch20Common::HC20_PATH_B_L1_B_BYTES + HcArch20Common::HC20_PATH_B_L1_GATE_BYTES)
            : (HC20_L1_B_ELEMS * sizeof(half));
        pipe->InitBuffer(a1Buf_, a1Bytes);
        pipe->InitBuffer(b1Buf_, b1Bytes);
        a1Local_ = a1Buf_.Get<half>();
        b1Local_ = b1Buf_.Get<half>();
        REGIST_MATMUL_OBJ(pipe, AscendC::GetSysWorkSpacePtr(), mm_, mmTiling);
    }

    __aicore__ inline void Finish()
    {
        mm_.End();
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Prepacked weight layout (weight_layout=1): the caller supplies each core's L1 b1 slice
    // already in the exact NZ layout produced by StageWeightSliceToB1AtStreamed, so one
    // contiguous GM->L1 DataCopy loads the whole slice. Host validates exact Qwen4 geometry
    // (rCore=32, hCore=256, C=4, R=256, D=8192); count = 262144 halfs = 16384 32-byte blocks,
    // within the dav-m200 DataCopy blockLen limit (65535).
    __aicore__ inline void LoadPackedB(const AscendC::GlobalTensor<half>& src, uint64_t offset, uint32_t count)
    {
        AscendC::DataCopy(b1Local_, src[offset], count);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Load an NZ [kActual/16, mPad, 16] slice of A from GM workspace into L1 a1Local_[0] (blocking).
    __aicore__ inline void LoadNzToA1(const AscendC::GlobalTensor<half>& wsNzGm, uint32_t k0, uint32_t mPad,
                                      uint32_t kActual)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(a1Local_, wsNzGm[static_cast<uint64_t>(k0) * mPad], kActual * mPad);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Async GM->L1 DMA into a1Local_[slot * a1SlotElems_] on MTE2 (caller manages paired MTE2_MTE1 / MTE1_MTE2).
    __aicore__ inline void LoadNzToA1SlotAsync(uint32_t slot, const AscendC::GlobalTensor<half>& wsNzGm,
                                               uint32_t k0, uint32_t mPad, uint32_t kActual)
    {
        AscendC::DataCopy(a1Local_[slot * a1SlotElems_], wsNzGm[static_cast<uint64_t>(k0) * mPad], kActual * mPad);
    }

    // Zero a1Local_[0..elems) once via UB scratch (used in decodeUbDirect so padded rows M..15 stay 0 across K-chunks).
    __aicore__ inline void ZeroA1(const AscendC::LocalTensor<half>& zeroScratchUb, uint32_t elems)
    {
        const uint32_t maxChunk = HC20_BSTAGE_HALF_ELEMS;
        const uint32_t initLen = (elems < maxChunk) ? elems : maxChunk;
        VecZeroHalf(zeroScratchUb, initLen);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t off = 0U; off < elems; off += maxChunk) {
            const uint32_t cur = (elems - off < maxChunk) ? (elems - off) : maxChunk;
            AscendC::DataCopy(a1Local_[off], zeroScratchUb, cur);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Stage M <= 4 rows of row-major UB xNorm[0..mActual, k0..k0+kActual) directly into L1 a1Local_[slot] NZ.
    // Caller guarantees rows [mActual, 16) of a1Local_[slot] were pre-zeroed via ZeroA1 and manages MTE3_MTE1/MTE1_MTE3.
    __aicore__ inline void StageDecodeXnormChunkToA1SlotAsync(
        uint32_t slot, const AscendC::LocalTensor<half>& xNormAllUb,
        uint32_t mActual, uint32_t k0, uint32_t kActual, uint32_t D)
    {
        const uint16_t kFracs = static_cast<uint16_t>(kActual / 16U);
        const AscendC::DataCopyParams rowUb2L1{kFracs, 1U, 0U, 15U};
        const uint32_t a1Base = slot * a1SlotElems_;
        for (uint32_t m = 0U; m < mActual; ++m) {
            AscendC::DataCopy(a1Local_[a1Base + m * 16U], xNormAllUb[static_cast<uint64_t>(m) * D + k0], rowUb2L1);
        }
    }

    // Streamed cross-tile 2 x 32 KB UB ping-pong weight staging overlapping GM->UB (MTE2) with UB->L1 ND->NZ (MTE3).
    // Caller allocates evM23[2]/evM32[2] ONCE per multi-tile staging loop (zero per-tile TPipe overhead!)
    // and preconditions nActual % 16 == 0 (true for all Path B rCore/hActual tiles).
    __aicore__ inline void StageWeightSliceToB1AtStreamed(
        const AscendC::GlobalTensor<half>& wGm, const AscendC::LocalTensor<half>& bStageUb,
        uint32_t b1DstOff, uint32_t n0, uint32_t nActual, uint32_t k0, uint32_t kActual, uint32_t kFull,
        const AscendC::TEventID evM23[2], const AscendC::TEventID evM32[2], uint32_t& stageSlot)
    {
        const uint32_t nPad = nActual; // caller guarantees nActual % 16 == 0
        const uint16_t kFracs = static_cast<uint16_t>(kActual / 16U);
        const uint16_t gmSrcStride = static_cast<uint16_t>((kFull - kActual) / 16U);
        uint32_t slotRows = HC20_BSTAGE_SLOT_ELEMS / kActual;
        if (slotRows > nPad) {
            slotRows = nPad;
        }
        slotRows = (slotRows / 16U) * 16U;
        if (slotRows == 0U) {
            slotRows = 16U;
        }
        const AscendC::LocalTensor<half> slots[2] = {bStageUb[0], bStageUb[HC20_BSTAGE_SLOT_ELEMS]};
        for (uint32_t r0 = 0U; r0 < nPad; r0 += slotRows) {
            const uint32_t rowsToStage = (nPad - r0 < slotRows) ? (nPad - r0) : slotRows;
            const uint32_t s = stageSlot;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evM32[s]);
            const uint64_t gmOff = static_cast<uint64_t>(n0 + r0) * kFull + k0;
            if (kFull == kActual) {
                AscendC::DataCopy(slots[s], wGm[gmOff], rowsToStage * kActual);
            } else {
                const AscendC::DataCopyParams gm2ub{
                    static_cast<uint16_t>(rowsToStage), kFracs, gmSrcStride, 0U};
                AscendC::DataCopy(slots[s], wGm[gmOff], gm2ub);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(evM23[s]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(evM23[s]);
            EmitUb2L1Nz(slots[s], b1DstOff, r0, rowsToStage, nPad, kActual, kFracs);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evM32[s]);
            stageSlot ^= 1U;
        }
    }

    // Clean single-buffer weight staging (64 KB bulk GM->UB + strided UB->L1 ND->NZ, zero TPipe event alloc).
    // Used by Path A and single padded slices (e.g., w_gate C <= 10).
    // NEVER uses DataCopy(L1, GM, Nd2NzParams) or DataCopy(L1, UB, Nd2NzParams).
    __aicore__ inline void StageWeightSliceToB1At(
        const AscendC::GlobalTensor<half>& wGm, const AscendC::LocalTensor<half>& bStageUb,
        uint32_t b1DstOff, uint32_t n0, uint32_t nActual, uint32_t k0, uint32_t kActual, uint32_t kFull)
    {
        const uint32_t nPad = HcArch20Common::AlignUpU32(nActual, 16U);
        const uint16_t kFracs = static_cast<uint16_t>(kActual / 16U);
        const uint16_t gmSrcStride = static_cast<uint16_t>((kFull - kActual) / 16U);
        uint32_t chunkRows = HC20_BSTAGE_HALF_ELEMS / kActual;
        if (chunkRows > nPad) {
            chunkRows = nPad;
        }
        chunkRows = (chunkRows / 16U) * 16U;
        if (chunkRows == 0U) {
            chunkRows = 16U;
        }
        for (uint32_t r0 = 0U; r0 < nPad; r0 += chunkRows) {
            const uint32_t rowsToStage = (nPad - r0 < chunkRows) ? (nPad - r0) : chunkRows;
            const uint32_t rowsValid = (r0 < nActual)
                ? ((nActual - r0 < rowsToStage) ? (nActual - r0) : rowsToStage)
                : 0U;
            if (rowsValid > 0U) {
                const uint64_t gmOff = static_cast<uint64_t>(n0 + r0) * kFull + k0;
                if (kFull == kActual) {
                    AscendC::DataCopy(bStageUb, wGm[gmOff], rowsValid * kActual);
                } else {
                    const AscendC::DataCopyParams gm2ub{
                        static_cast<uint16_t>(rowsValid), kFracs, gmSrcStride, 0U};
                    AscendC::DataCopy(bStageUb, wGm[gmOff], gm2ub);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (rowsValid < rowsToStage) {
                VecZeroHalf(bStageUb[rowsValid * kActual], (rowsToStage - rowsValid) * kActual);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            EmitUb2L1Nz(bStageUb, b1DstOff, r0, rowsToStage, nPad, kActual, kFracs);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void StageWeightSliceToB1(
        const AscendC::GlobalTensor<half>& wGm, const AscendC::LocalTensor<half>& bStageUb,
        uint32_t n0, uint32_t nActual, uint32_t k0, uint32_t kActual, uint32_t kFull)
    {
        StageWeightSliceToB1At(wGm, bStageUb, 0U, n0, nActual, k0, kActual, kFull);
    }

    // Execute one Cube GEMM tile on a1Local_[a1Slot * a1SlotElems_] and b1Local_[b1Off] -> cUb (fp32 NZ)
    // WITHOUT PIPE_ALL so MTE2 / MTE3 run in parallel (only PIPE_V barrier after copy_matrix_cc_to_ubuf).
    __aicore__ inline void ComputeTileToUbNoBarrier(
        const AscendC::LocalTensor<float>& cUb, uint32_t a1Slot, uint32_t b1Off,
        uint32_t mActual, uint32_t nActual, uint32_t kActual)
    {
        mm_.SetOrgShape(static_cast<int32_t>(mTile_), static_cast<int32_t>(nActual),
                        static_cast<int32_t>(kActual), static_cast<int32_t>(kActual));
        mm_.SetTail(static_cast<int32_t>(mActual), static_cast<int32_t>(nActual), static_cast<int32_t>(kActual));
        mm_.SetTensorA(a1Local_[a1Slot * a1SlotElems_], false);
        mm_.SetTensorB(b1Local_[b1Off], true);
        mm_.Iterate();
        mm_.GetTensorC<true>(cUb, 0, true);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Execute one Cube GEMM tile on already-staged A (in a1Local_) and B (in b1Local_[b1Off]) -> cUb (fp32 NZ).
    __aicore__ inline void ComputeTileToUbFromB1Off(
        const AscendC::LocalTensor<float>& cUb, uint32_t b1Off, uint32_t mActual, uint32_t nActual, uint32_t kActual)
    {
        mm_.SetOrgShape(static_cast<int32_t>(mTile_), static_cast<int32_t>(nActual),
                        static_cast<int32_t>(kActual), static_cast<int32_t>(kActual));
        mm_.SetTail(static_cast<int32_t>(mActual), static_cast<int32_t>(nActual), static_cast<int32_t>(kActual));
        mm_.SetTensorA(a1Local_, false);
        mm_.SetTensorB(b1Local_[b1Off], true);
        mm_.Iterate();
        mm_.GetTensorC<true>(cUb, 0, true);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Execute one Cube GEMM tile on already-staged A (in a1Local_) and B (in b1Local_[0]) -> cUb (fp32 NZ).
    __aicore__ inline void ComputeTileToUb(
        const AscendC::LocalTensor<float>& cUb, uint32_t mActual, uint32_t nActual, uint32_t kActual)
    {
        ComputeTileToUbFromB1Off(cUb, 0U, mActual, nActual, kActual);
    }

    // G1 helper: accumulate one K-chunk of down_raw[:, n0:n0+nActual] into accUb (A already in a1Local_).
    __aicore__ inline void RunDownGemm(
        const AscendC::GlobalTensor<half>& wDownGm, const AscendC::LocalTensor<half>& bStageUb,
        const AscendC::LocalTensor<float>& cUb, const AscendC::LocalTensor<float>& accUb,
        uint32_t mActual, uint32_t mPad, uint32_t n0, uint32_t nActual, uint32_t k0, uint32_t kActual,
        uint32_t D, bool isFirstK)
    {
        StageWeightSliceToB1(wDownGm, bStageUb, n0, nActual, k0, kActual, D);
        ComputeTileToUb(cUb, mActual, nActual, kActual);
        const uint32_t nPad = HcArch20Common::AlignUpU32(nActual, 16U);
        const uint32_t elems = mPad * nPad;
        if (isFirstK) {
            VecCopyF32(accUb, cUb, elems);
        } else {
            VecAddF32(accUb, accUb, cUb, elems);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // G3 helper: accumulate one K-chunk of gate_raw[:, 0:C] into accG3Ub (A already in a1Local_).
    __aicore__ inline void RunGateGemm(
        const AscendC::GlobalTensor<half>& wGateGm, const AscendC::LocalTensor<half>& bStageUb,
        const AscendC::LocalTensor<float>& cUb, const AscendC::LocalTensor<float>& accG3Ub,
        uint32_t mActual, uint32_t mPad, uint32_t C, uint32_t k0, uint32_t kActual, uint32_t D, bool isFirstK)
    {
        StageWeightSliceToB1(wGateGm, bStageUb, 0U, C, k0, kActual, D);
        ComputeTileToUb(cUb, mActual, C, kActual);
        const uint32_t elems = mPad * 16U;
        if (isFirstK) {
            VecCopyF32(accG3Ub, cUb, elems);
        } else {
            VecAddF32(accG3Ub, accG3Ub, cUb, elems);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // G2 helper: compute full up[:, d0:d0+hActual] = down_act @ w_up[d0:d0+hActual, 0:R]^T into upOutUb.
    // When R <= kChunk and A is already preloaded in a1Local_, runs in a single K pass without reloading A.
    __aicore__ inline void RunUpGemm(
        const AscendC::GlobalTensor<half>& wsDownCore, const AscendC::GlobalTensor<half>& wUpGm,
        const AscendC::LocalTensor<half>& bStageUb, const AscendC::LocalTensor<float>& cUb,
        const AscendC::LocalTensor<float>& upAccUb, uint32_t d0, uint32_t mActual, uint32_t mPad,
        uint32_t hActual, uint32_t R, uint32_t kChunk, bool aPreloadedSingleK)
    {
        if (aPreloadedSingleK) {
            StageWeightSliceToB1(wUpGm, bStageUb, d0, hActual, 0U, R, R);
            ComputeTileToUb(cUb, mActual, hActual, R);
            return;
        }
        const uint32_t elems = mPad * hActual;
        for (uint32_t k0 = 0U; k0 < R; k0 += kChunk) {
            const uint32_t kActual = (R - k0 < kChunk) ? (R - k0) : kChunk;
            LoadNzToA1(wsDownCore, k0, mPad, kActual);
            StageWeightSliceToB1(wUpGm, bStageUb, d0, hActual, k0, kActual, R);
            ComputeTileToUb(cUb, mActual, hActual, kActual);
            if (k0 == 0U) {
                VecCopyF32(upAccUb, cUb, elems);
            } else {
                VecAddF32(upAccUb, upAccUb, cUb, elems);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void EmitUb2L1Nz(
        const AscendC::LocalTensor<half>& srcUb, uint32_t b1DstOff, uint32_t r0,
        uint32_t rowsToStage, uint32_t nPad, uint32_t kActual, uint16_t kFracs)
    {
        if (rowsToStage < static_cast<uint32_t>(kFracs)) {
            const AscendC::DataCopyParams ub2l1Row{kFracs, 1U, 0U, static_cast<uint16_t>(nPad - 1U)};
            for (uint32_t r = 0U; r < rowsToStage; ++r) {
                AscendC::DataCopy(b1Local_[b1DstOff + (r0 + r) * 16U], srcUb[r * kActual], ub2l1Row);
            }
        } else {
            const AscendC::DataCopyParams ub2l1Col{
                static_cast<uint16_t>(rowsToStage), 1U, static_cast<uint16_t>(kFracs - 1U), 0U};
            for (uint32_t j = 0U; j < kFracs; ++j) {
                AscendC::DataCopy(b1Local_[b1DstOff + j * nPad * 16U + r0 * 16U], srcUb[j * 16U], ub2l1Col);
            }
        }
    }

    AscendC::TPipe* pipe_ = nullptr;
    uint32_t mTile_ = HcArch20Common::HC20_M_TILE_PATH_A;
    uint32_t a1SlotElems_ = HC20_L1_A_ELEMS;
    AscendC::TBuf<AscendC::TPosition::A1> a1Buf_;
    AscendC::TBuf<AscendC::TPosition::B1> b1Buf_;
    AscendC::LocalTensor<half> a1Local_;
    AscendC::LocalTensor<half> b1Local_;
    HcArch20Matmul mm_;
};

} // namespace HcArch20

#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
#endif // TEXT_GATED_RESIDUAL_CUBE_ARCH20_H
