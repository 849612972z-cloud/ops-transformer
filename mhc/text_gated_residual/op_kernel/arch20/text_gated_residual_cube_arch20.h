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

// P66 (GM 512B-aligned bandwidth) + P34 (weight load reuse): the UB staging arena (68 KB) holds one 32 KB
// source slot (bulk GM->UB load, up to rows*K = 16384 halfs) and one padded 34 KB NZ destination slot
// (in-UB vector reorder output). MTE2 of the next tile and MTE3 of the previous tile overlap on separate
// pipes around the (tiny) vector transpose.
static constexpr uint32_t HC20_GM_ALIGN_BYTES = 512U;                         // P66 target GM alignment (bytes)
static constexpr uint32_t HC20_NZ_STAGE_TILE_HALFS = 16384U;                  // 32 KB source tile (half elems)
static constexpr uint32_t HC20_NZ_STAGE_DST_BASE = HC20_NZ_STAGE_TILE_HALFS;  // NZ dst slot follows the src slot
// P66: NZ destination uses a padded odd block stride (rows + 1) to avoid UB bank-group conflicts,
// so the dst slot holds up to tileElems (16384) + kSubK (<=1024) = 17408 halfs (34 KB).
static constexpr uint32_t HC20_NZ_STAGE_DST_SLOT_HALFS = 17408U;
static constexpr uint32_t HC20_NZ_MAX_TILES = 64U;                            // max tiles per streamed batch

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

    // ------------------------------------------------------------------------------------------------------------
    // P66 + P34 bulk weight staging (Path B, standard ND weight_layout=0):
    //   1) large GM->UB block loads aligned on 512B row boundaries (one 2D block per row slice, or one contiguous
    //      full-row block when kSubK == kFull, e.g. w_up rows [R] contiguous);
    //   2) in-UB NZ reorder via full-width vector additions (8-block / 256B repeats, dstBlkStride = rows);
    //   3) ONE contiguous (all rows) or large-block strided UB->L1 DataCopy per tile, replacing the per-row /
    //      per-kFrac 32B-block DataCopy fragments of StageWeightSliceToB1AtStreamed.
    // The 64 KB UB staging arena is split into 2 src slots + 2 dst slots (16 KB each) so MTE2, V(Gather) and
    // MTE3 overlap across tiles (hardware event ping-pong, zero per-tile event allocation).
    // ------------------------------------------------------------------------------------------------------------
    struct HcStageTileDesc {
        uint64_t gmOff;
        uint32_t b1Off;
        uint32_t kSubK;
        uint32_t kFull;
        uint32_t rcur;
        uint32_t fcur;
        uint32_t nPad;
    };

    // P66: pick a staging tile shape fitting one 32 KB slot (rows * fracs * 16 halfs <= 16384).
    // Rows contiguous at full K (kLen == kFull, kStart == 0, e.g. w_up) split rows to keep GM loads contiguous;
    // otherwise (w_down K-chunk slices out of D) split K into 512B-aligned row blocks (kSubK multiple of 256 halfs
    // whenever the budget allows) with all rows of the NZ block staged together for a contiguous UB->L1 store.
    __aicore__ inline void PlanNdStage(uint32_t nActual, uint32_t kLen, uint32_t kFull, uint32_t kStart,
                                       uint32_t& rowTile, uint32_t& fracTile) const
    {
        const uint32_t kFracs = kLen / 16U;
        const uint32_t slotHalves = HC20_NZ_STAGE_TILE_HALFS;
        rowTile = nActual;
        fracTile = kFracs;
        if (static_cast<uint64_t>(nActual) * static_cast<uint64_t>(kLen) >
            static_cast<uint64_t>(slotHalves)) {
            const uint32_t rowSplit = (kLen == kFull && kStart == 0U)
                ? ((slotHalves / kLen) / 16U) * 16U : 0U;
            if (rowSplit >= 16U) {
                rowTile = (rowSplit > nActual) ? nActual : rowSplit;
                fracTile = kFracs;
            } else {
                rowTile = nActual;
                fracTile = slotHalves / (nActual * 16U);
                if (fracTile == 0U) {
                    rowTile = 16U;
                    fracTile = slotHalves / (16U * 16U);
                }
                if (fracTile == 0U) {
                    fracTile = 1U;
                }
            }
        }
        if (fracTile > kFracs) {
            fracTile = kFracs;
        }
        if (rowTile > nActual) {
            rowTile = nActual;
        }
    }

    // P66: in-UB ND->NZ block transpose executed on the vector unit at 8-block (256B) width.
    // src layout: row-major [rcur rows][fcur * 16 halfs]; dst layout: NZ [fcur][rcur+1][16] (one padding
    // block per kFrac keeps the dst block stride odd so the 8 blocks of a repeat never share a UB bank
    // group -- otherwise the transpose serializes 8x).
    // For each group of up to 8 kFracs (j0): one vadds with mask = jcur*16 halfs, repeat = rcur:
    //   block(r, j0+b) -> block(j0+b, r) via srcBlkStride=1, srcRepStride=fcur, dstBlkStride=rcur+1,
    //   dstRepStride=1. Only ceil(fcur/8) vector instructions per tile (e.g., 2 for 16 kFracs).
    __aicore__ inline void EmitUbNzTranspose(const AscendC::LocalTensor<half>& dstSlot,
                                             const AscendC::LocalTensor<half>& srcSlot,
                                             uint32_t rcur, uint32_t fcur)
    {
        constexpr uint32_t BLKS_PER_REP = 8U;
        const uint32_t dstRowStride = rcur + 1U;
        for (uint32_t j0 = 0U; j0 < fcur; j0 += BLKS_PER_REP) {
            const uint32_t jcur = (fcur - j0 < BLKS_PER_REP) ? (fcur - j0) : BLKS_PER_REP;
            const AscendC::UnaryRepeatParams params(
                static_cast<uint16_t>(dstRowStride), 1U, 1U, static_cast<uint8_t>(fcur));
            AscendC::Adds(dstSlot[j0 * dstRowStride * 16U], srcSlot[j0 * 16U], static_cast<half>(0.0f),
                          static_cast<uint64_t>(jcur * 16U), static_cast<uint8_t>(rcur), params);
        }
    }

    __aicore__ inline void AppendNdSliceTiles(
        HcStageTileDesc* tiles, uint32_t& numTiles, uint32_t maxTiles,
        uint32_t n0, uint32_t nActual, uint32_t kFull, uint32_t kStart, uint32_t kLen,
        uint32_t b1BlockOff) const
    {
        if (nActual == 0U || kLen == 0U) {
            return;
        }
        const uint32_t nPad = HcArch20Common::AlignUpU32(nActual, 16U);
        const uint32_t kFracs = kLen / 16U;
        uint32_t rowTile = 0U;
        uint32_t fracTile = 0U;
        PlanNdStage(nActual, kLen, kFull, kStart, rowTile, fracTile);
        for (uint32_t r0 = 0U; r0 < nActual; r0 += rowTile) {
            const uint32_t rcur = (nActual - r0 < rowTile) ? (nActual - r0) : rowTile;
            for (uint32_t kf0 = 0U; kf0 < kFracs; kf0 += fracTile) {
                if (numTiles >= maxTiles) {
                    return;
                }
                const uint32_t fcur = (kFracs - kf0 < fracTile) ? (kFracs - kf0) : fracTile;
                HcStageTileDesc& t = tiles[numTiles++];
                t.gmOff = static_cast<uint64_t>(n0 + r0) * static_cast<uint64_t>(kFull) +
                          static_cast<uint64_t>(kStart + kf0 * 16U);
                t.b1Off = b1BlockOff + kf0 * nPad * 16U + r0 * 16U;
                t.kSubK = fcur * 16U;
                t.kFull = kFull;
                t.rcur = rcur;
                t.fcur = fcur;
                t.nPad = nPad;
            }
        }
    }

    __aicore__ inline void IssueNdTileLoad(const AscendC::GlobalTensor<half>& wGm,
                                           const AscendC::LocalTensor<half>& srcSlot,
                                           const HcStageTileDesc& t)
    {
        if (t.kSubK == t.kFull) {
            // Full-row contiguous GM load (w_up: [rcur rows, R] contiguous, 512B-multiple row pitch).
            AscendC::DataCopy(srcSlot, wGm[t.gmOff],
                              t.rcur * t.kSubK);
        } else {
            // 512B-aligned strided row-block GM load (w_down: rows of kSubK halfs pitched by kFull).
            const AscendC::DataCopyParams gm2ub{
                static_cast<uint16_t>(t.rcur), static_cast<uint16_t>(t.kSubK / 16U),
                static_cast<uint16_t>((t.kFull - t.kSubK) / 16U), 0U};
            AscendC::DataCopy(srcSlot, wGm[t.gmOff], gm2ub);
        }
    }

    __aicore__ inline void IssueNdTileStore(const AscendC::LocalTensor<half>& dstSlot,
                                            const HcStageTileDesc& t)
    {
        // Padded source layout [fcur][rcur+1][16]: skip the 1 padding block per kFrac (srcStride=1).
        // When all NZ rows are staged the L1 destination is contiguous (dstStride=0); row-split / w_gate
        // tiles write only their valid rows with dstStride = nPad - rcur blocks.
        const uint16_t dstStride = (t.rcur == t.nPad) ? 0U : static_cast<uint16_t>(t.nPad - t.rcur);
        const AscendC::DataCopyParams nz2l1{
            static_cast<uint16_t>(t.fcur), static_cast<uint16_t>(t.rcur), 1U, dstStride};
        AscendC::DataCopy(b1Local_[t.b1Off], dstSlot, nz2l1);
    }

    // A3 (搬运与计算重叠): stateful ND-tile stream context so a caller can interleave weight staging with
    // Cube compute. The src/dst UB slots are shared across steps; the V_MTE2 / MTE3_V tokens carry over
    // from one step into the next (produced at the end of one step, consumed at the start of the next), so
    // consecutive steps stay pipelined with no PIPE_ALL drain between them. The caller decouples each
    // staged L1 B region from its Cube read with its own MTE3_MTE1 event.
    struct HcNdStreamCtx {
        AscendC::TEventID evM2V;
        AscendC::TEventID evVM2;
        AscendC::TEventID evVM3;
        AscendC::TEventID evM3V;
    };

    __aicore__ inline void BeginNdStream(HcNdStreamCtx& ctx)
    {
        ctx.evM2V = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
        ctx.evVM2 = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ctx.evVM3 = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ctx.evM3V = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ctx.evVM2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ctx.evM3V);
    }

    __aicore__ inline void EndNdStream(HcNdStreamCtx& ctx)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ctx.evVM2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ctx.evM3V);
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(ctx.evM2V);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(ctx.evVM2);
        pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(ctx.evVM3);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(ctx.evM3V);
    }

    // Stream a tile list through a persistent context (no event alloc / no PIPE_ALL drain).
    __aicore__ inline void StreamNdTilesStep(const AscendC::GlobalTensor<half>& wGm,
                                             const AscendC::LocalTensor<half>& stageUb,
                                             const HcStageTileDesc* tiles, uint32_t numTiles,
                                             const HcNdStreamCtx& ctx)
    {
        if (numTiles == 0U) {
            return;
        }
        const AscendC::LocalTensor<half> srcSlot = stageUb[0];
        const AscendC::LocalTensor<half> dstSlot = stageUb[HC20_NZ_STAGE_DST_BASE];
        // Consumes the V_MTE2 token carried from the previous step (or the initial token from BeginNdStream).
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ctx.evVM2);
        // Prologue: prefetch tile 0 on MTE2 into the source slot.
        IssueNdTileLoad(wGm, srcSlot, tiles[0]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ctx.evM2V);

        for (uint32_t i = 0U; i < numTiles; ++i) {
            const HcStageTileDesc& t = tiles[i];
            const uint32_t rcur = static_cast<uint32_t>(t.rcur);
            const uint32_t fcur = static_cast<uint32_t>(t.fcur);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ctx.evM2V);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ctx.evM3V);
            EmitUbNzTranspose(dstSlot, srcSlot, rcur, fcur);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ctx.evVM2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ctx.evVM3);
            if (i + 1U < numTiles) {
                // Next tile's GM->UB load (MTE2) overlaps this tile's UB->L1 store (MTE3).
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ctx.evVM2);
                IssueNdTileLoad(wGm, srcSlot, tiles[i + 1U]);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ctx.evM2V);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ctx.evVM3);
            IssueNdTileStore(dstSlot, t);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ctx.evM3V);
        }
    }

    __aicore__ inline void StreamNdTiles(const AscendC::GlobalTensor<half>& wGm,
                                         const AscendC::LocalTensor<half>& stageUb,
                                         const HcStageTileDesc* tiles, uint32_t numTiles)
    {
        if (numTiles == 0U) {
            return;
        }
        HcNdStreamCtx ctx;
        BeginNdStream(ctx);
        StreamNdTilesStep(wGm, stageUb, tiles, numTiles, ctx);
        EndNdStream(ctx);
    }

    // Stream one core's ENTIRE w_down slice [rStart..rStart+rCore, 0..D] (standard ND) into L1 b1 NZ once.
    __aicore__ inline void StreamWeightDownNd(
        const AscendC::GlobalTensor<half>& wDownGm, const AscendC::LocalTensor<half>& stageUb,
        uint32_t rStart, uint32_t rCore, uint32_t D, uint32_t kChunk)
    {
        const uint32_t nPad = HcArch20Common::AlignUpU32(rCore, 16U);
        HcStageTileDesc tiles[HC20_NZ_MAX_TILES];
        uint32_t numTiles = 0U;
        for (uint32_t k0 = 0U; k0 < D; k0 += kChunk) {
            const uint32_t kActual = (D - k0 < kChunk) ? (D - k0) : kChunk;
            uint32_t rowTile = 0U;
            uint32_t fracTile = 0U;
            PlanNdStage(rCore, kActual, D, k0, rowTile, fracTile);
            const uint32_t kFracs = kActual / 16U;
            const uint32_t need = ((rCore + rowTile - 1U) / rowTile) *
                                  ((kFracs + fracTile - 1U) / fracTile);
            if (numTiles + need > HC20_NZ_MAX_TILES) {
                StreamNdTiles(wDownGm, stageUb, tiles, numTiles);
                numTiles = 0U;
            }
            AppendNdSliceTiles(tiles, numTiles, HC20_NZ_MAX_TILES, rStart, rCore, D, k0, kActual, k0 * nPad);
        }
        StreamNdTiles(wDownGm, stageUb, tiles, numTiles);
    }

    // Stream one core's ENTIRE w_up slice [ch*H + hStart + h0 .., 0..R] (standard ND) into L1 b1 NZ once.
    __aicore__ inline void StreamWeightUpNd(
        const AscendC::GlobalTensor<half>& wUpGm, const AscendC::LocalTensor<half>& stageUb,
        uint32_t hStart, uint32_t hCore, uint32_t hTile, uint32_t C, uint32_t H, uint32_t R)
    {
        HcStageTileDesc tiles[HC20_NZ_MAX_TILES];
        uint32_t numTiles = 0U;
        for (uint32_t h0Sub = 0U; h0Sub < hCore; h0Sub += hTile) {
            const uint32_t hActual = (hCore - h0Sub < hTile) ? (hCore - h0Sub) : hTile;
            uint32_t rowTile = 0U;
            uint32_t fracTile = 0U;
            PlanNdStage(hActual, R, R, 0U, rowTile, fracTile);
            const uint32_t kFracs = R / 16U;
            const uint32_t need = ((hActual + rowTile - 1U) / rowTile) *
                                  ((kFracs + fracTile - 1U) / fracTile);
            for (uint32_t ch = 0U; ch < C; ++ch) {
                if (numTiles + need > HC20_NZ_MAX_TILES) {
                    StreamNdTiles(wUpGm, stageUb, tiles, numTiles);
                    numTiles = 0U;
                }
                const uint32_t d0 = ch * H + hStart + h0Sub;
                const uint32_t b1Off = (ch * hCore + h0Sub) * R;
                AppendNdSliceTiles(tiles, numTiles, HC20_NZ_MAX_TILES, d0, hActual, R, 0U, R, b1Off);
            }
        }
        StreamNdTiles(wUpGm, stageUb, tiles, numTiles);
    }

    // A3: stage one K-chunk slice [k0, k0+kActual) of this core's w_down ND rows into L1 B NZ through the
    // caller's persistent context (no PIPE_ALL; caller orders MTE3->MTE1 with its own event).
    __aicore__ inline void StageWeightDownChunkNd(
        const AscendC::GlobalTensor<half>& wGm, const AscendC::LocalTensor<half>& stageUb,
        uint32_t rStart, uint32_t rCore, uint32_t D, uint32_t k0, uint32_t kActual,
        const HcNdStreamCtx& ctx)
    {
        const uint32_t nPad = HcArch20Common::AlignUpU32(rCore, 16U);
        HcStageTileDesc tiles[HC20_NZ_MAX_TILES];
        uint32_t numTiles = 0U;
        AppendNdSliceTiles(tiles, numTiles, HC20_NZ_MAX_TILES, rStart, rCore, D, k0, kActual, k0 * nPad);
        StreamNdTilesStep(wGm, stageUb, tiles, numTiles, ctx);
    }

    // A3: stage one (h0Sub, ch) slice [hActual rows x R] of this core's w_up ND rows into L1 B NZ.
    __aicore__ inline void StageWeightUpSliceNd(
        const AscendC::GlobalTensor<half>& wGm, const AscendC::LocalTensor<half>& stageUb,
        uint32_t hStart, uint32_t hCore, uint32_t hTile, uint32_t H, uint32_t R,
        uint32_t h0Sub, uint32_t ch, const HcNdStreamCtx& ctx)
    {
        const uint32_t hActual = (hCore - h0Sub < hTile) ? (hCore - h0Sub) : hTile;
        HcStageTileDesc tiles[HC20_NZ_MAX_TILES];
        uint32_t numTiles = 0U;
        const uint32_t d0 = ch * H + hStart + h0Sub;
        const uint32_t b1Off = (ch * hCore + h0Sub) * R;
        AppendNdSliceTiles(tiles, numTiles, HC20_NZ_MAX_TILES, d0, hActual, R, 0U, R, b1Off);
        StreamNdTilesStep(wGm, stageUb, tiles, numTiles, ctx);
    }

    // P66 + P34 w_gate: 512B-aligned large GM->UB load of the [C, kActual] chunk, in-UB NZ reorder to
    // [kFracs, C, 16], then ONE strided UB->L1 DMA writing only the valid rows (blockLen = C blocks,
    // dstStride = 16 - C blocks) into the pre-zeroed 16-row padded gate L1 slot; padded rows stay zero.
    // needZeroPadded=false is used when the dedicated L1 gate slot was already zeroed for this invocation.
    __aicore__ inline void StreamGateChunkNd(
        const AscendC::GlobalTensor<half>& wGateGm, const AscendC::LocalTensor<half>& stageUb,
        uint32_t n0, uint32_t nActual, uint32_t k0, uint32_t kActual, uint32_t kFull,
        uint32_t b1BaseOff, bool needZeroPadded)
    {
        if (nActual == 0U || kActual == 0U) {
            return;
        }
        if (needZeroPadded) {
            const uint32_t totalHalfs = kActual * 16U; // [kActual/16, 16 padded rows, 16]
            const uint32_t zeroChunk = 8192U;          // 16 KB zero scratch (fits the dst slot)
            const AscendC::LocalTensor<half> zeroUb = stageUb[HC20_NZ_STAGE_DST_BASE];
            VecZeroHalf(zeroUb, zeroChunk);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t off = 0U; off < totalHalfs; off += zeroChunk) {
                const uint32_t cur = (totalHalfs - off < zeroChunk)
                    ? (totalHalfs - off) : zeroChunk;
                AscendC::DataCopy(b1Local_[b1BaseOff + off], zeroUb, cur);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        uint32_t rowTile = 0U;
        uint32_t fracTile = 0U;
        PlanNdStage(nActual, kActual, kFull, k0, rowTile, fracTile);
        const uint32_t kFracs = kActual / 16U;
        const uint32_t need = ((nActual + rowTile - 1U) / rowTile) *
                              ((kFracs + fracTile - 1U) / fracTile);
        if (need <= HC20_NZ_MAX_TILES) {
            HcStageTileDesc tiles[HC20_NZ_MAX_TILES];
            uint32_t numTiles = 0U;
            AppendNdSliceTiles(tiles, numTiles, HC20_NZ_MAX_TILES, n0, nActual, kFull, k0, kActual, b1BaseOff);
            StreamNdTiles(wGateGm, stageUb, tiles, numTiles);
        } else {
            // Defensive chunked fallback (unreachable for validated C <= 10, kActual <= 1024).
            for (uint32_t kk = 0U; kk < kActual; kk += 256U) {
                const uint32_t cur = (kActual - kk < 256U) ? (kActual - kk) : 256U;
                HcStageTileDesc tiles[HC20_NZ_MAX_TILES];
                uint32_t numTiles = 0U;
                AppendNdSliceTiles(tiles, numTiles, HC20_NZ_MAX_TILES, n0, nActual, kFull, k0 + kk, cur,
                                   b1BaseOff + kk * 16U);
                StreamNdTiles(wGateGm, stageUb, tiles, numTiles);
            }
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
