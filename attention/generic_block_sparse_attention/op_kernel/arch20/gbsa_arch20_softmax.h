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
 * \file gbsa_arch20_softmax.h
 * \brief Vector stage 1 of the arch20 GBSA kernel: scale, exactMask (union),
 *        causal/residual tail mask, online row max, exp, row sum, P cast.
 *
 * Dav-m200 vector reduction contract (probe-verified, stage2/probes/mb_primitives):
 *   - `ReduceRepeat<MAX>` (vcmax) writes a value/index PAIR per repeat: with
 *     dstRepStride = 1 the value of row r lands at index 2r and the (integer) max
 *     index at 2r+1. The row vectors therefore live at a 2-element stride over a
 *     32-element slot (value_r at 2r); a 32-wide element-wise Max/Add/Sub/Exp
 *     keeps them consistent, and the broadcast reads only the even lanes.
 *   - `ReduceRepeat<SUM>` (vcadd) writes one result per repeat, so
 *     dstRepStride = 2 places the row sums at the same even lanes.
 *   - `Duplicate(dst + 16r, value, mask=16, repeat=32, blkStride=1,
 *     repeatStride=32 blocks)` fills one row of the 512-column padded NZ image
 *     (32 column fractals). A repeat of 16 only covers the first 256 columns.
 *   - `SetTail` must carry the full padded M/N/K: a partial tailN re-partitions
 *     the multi-round N iteration and corrupts valid columns, and tailK is
 *     ignored. The arch20 kernel masks invalid columns explicitly instead.
 *   - All casts are CAST_NONE (errata E10).
 */
#ifndef GBSA_ARCH20_SOFTMAX_H
#define GBSA_ARCH20_SOFTMAX_H

#include "kernel_operator.h"
#include "gbsa_arch20_common.h"
#include "gbsa_arch20_sync.h"

namespace GbsaKernelArch20 {

constexpr uint32_t EXACT_MASK_COLUMNS = KV_TILE_TOKENS; // words per tile
constexpr uint32_t EXACT_MASK_SIGN_BIT = 31U;
constexpr float EXACT_MASK_MIN_VALUE = -3.402823466e+38F; // same sentinel as the source
constexpr float ROW_SCALE_EPS = 1.0e-30F;

class GbsaArch20Softmax {
public:
    // Mode A buffers. Union adds the exactMask scratch on demand so that the
    // mode-A peak stays below the 240 KiB budget.
    __aicore__ inline void Init(TPipe* pipe)
    {
        pipe_ = pipe;
        pipe_->InitBuffer(vecBuf_, 8U * 32U * sizeof(float));
        pipe_->InitBuffer(maskBuf_, S_TILE_ELEMS / 32U * sizeof(float)); // 256 floats
        pipe_->InitBuffer(bcastBuf_, S_TILE_ELEMS * sizeof(float));
        pipe_->InitBuffer(finBuf_, Q_ROWS_PAD * sizeof(float)); // contiguous final rows
        BindBuffers();
    }

    // Union-only scratch: 512 mask words + 512-float slot vector + sentinel + a
    // full 8192-float NZ mask image (38 KiB). Mode A never allocates it.
    __aicore__ inline void InitUnionBuffers(TPipe* pipe)
    {
        pipe_->InitBuffer(unionWordBuf_, (EXACT_MASK_COLUMNS + 8U) * sizeof(int32_t));
        pipe_->InitBuffer(unionSlotBuf_, EXACT_MASK_COLUMNS * sizeof(float));
        pipe_->InitBuffer(unionNzBuf_, S_TILE_ELEMS * sizeof(float));
        unionWords_ = unionWordBuf_.Get<int32_t>();
        unionSlot_ = unionSlotBuf_.Get<float>();
        unionNz_ = unionNzBuf_.Get<float>();
    }

    __aicore__ inline void BeginTask()
    {
        AscendC::Duplicate(rowMaxOld_, NEG_INF_VALUE, 32);
        AscendC::Duplicate(rowSumOld_, 0.0F, 32);
        AscendC::Duplicate(rowAlpha_, 0.0F, 32);
        GbsaArch20Sync::StageBarrier();
    }

    // Mode A: scale + causal/residual tail mask + online softmax on one kv tile.
    // exactMask is not used.
    __aicore__ inline void Process(const AscendC::LocalTensor<float>& sUb, const AscendC::LocalTensor<half>& pUb,
                                   uint32_t validCols, float scale)
    {
        AscendC::Muls(sUb, sUb, scale, static_cast<int32_t>(S_TILE_ELEMS));
        ApplyTailMask(sUb, validCols);
        GbsaArch20Sync::StageBarrier();
        OnlineUpdate(sUb, pUb, false);
    }

    // Mode B (union): scale + exactMask (+ tail mask) + online softmax.
    // `maskGm` is the exactMask base for this (kvHead, group) at the tile's first
    // column; slot(row) = (rowBase + row) / groupSize.
    __aicore__ inline void ProcessUnion(const AscendC::LocalTensor<float>& sUb, const AscendC::LocalTensor<half>& pUb,
                                        uint32_t validCols, float scale, const AscendC::GlobalTensor<int32_t>& maskGm,
                                        uint32_t rowBase, uint32_t groupSize)
    {
        AscendC::Muls(sUb, sUb, scale, static_cast<int32_t>(S_TILE_ELEMS));
        ApplyExactMask(sUb, validCols, maskGm, rowBase, groupSize);
        ApplyTailMask(sUb, validCols);
        GbsaArch20Sync::StageBarrier();
        OnlineUpdate(sUb, pUb, true);
    }

    __aicore__ inline const AscendC::LocalTensor<float>& Alpha() const
    {
        return rowAlpha_;
    }

    // Contiguous (16-float) per-row rescale factor exp(m_old - m_new). rowAlpha_ is
    // the interleaved 32-slot image (value at lane 2r), so a compaction pass is
    // required before it can be broadcast row-by-row over the padded NZ O image.
    __aicore__ inline AscendC::LocalTensor<float> AlphaRows()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t r = 0; r < Q_ROWS_PAD; ++r) {
            finalRows_.SetValue(static_cast<int32_t>(r), rowAlpha_.GetValue(static_cast<int32_t>(2U * r)));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        GbsaArch20Sync::StageBarrier();
        return finalRows_;
    }

    // Contiguous (16-float) reciprocal of the running sum: invL[r] = 1/max(l[r], eps),
    // and 0 for a fully masked row. Used to normalize O before the final/partial store.
    __aicore__ inline AscendC::LocalTensor<float> FinalRows()
    {
        // inv = min(1/max(l, eps), l * 1e30): exactly 0 when l == 0 (fully masked
        // row -> O is exactly 0), exactly 1/l otherwise.
        AscendC::Maxs(rowTmp2_, rowSumOld_, ROW_SCALE_EPS, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Duplicate(rowTmp_, 1.0F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Div(rowTmp_, rowTmp_, rowTmp2_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Muls(rowTmp2_, rowSumOld_, 1.0e30F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Min(rowTmp_, rowTmp_, rowTmp2_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t r = 0; r < Q_ROWS_PAD; ++r) {
            finalRows_.SetValue(static_cast<int32_t>(r), rowTmp_.GetValue(static_cast<int32_t>(2U * r)));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        GbsaArch20Sync::StageBarrier();
        return finalRows_;
    }

    // Contiguous partial LSE = m + ln(max(l, eps)) at the even lanes.
    __aicore__ inline AscendC::LocalTensor<float> PartialLse()
    {
        AscendC::Maxs(rowTmp_, rowSumOld_, ROW_SCALE_EPS, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Ln(rowTmp_, rowTmp_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Add(rowTmp_, rowTmp_, rowMaxOld_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t r = 0; r < Q_ROWS_PAD; ++r) {
            finalRows_.SetValue(static_cast<int32_t>(r), rowTmp_.GetValue(static_cast<int32_t>(2U * r)));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        GbsaArch20Sync::StageBarrier();
        return finalRows_;
    }

private:
    __aicore__ inline void BindBuffers()
    {
        vec_ = vecBuf_.Get<float>();
        maskPat_ = maskBuf_.Get<float>();
        rowBcast_ = bcastBuf_.Get<float>();
        finalRows_ = finBuf_.Get<float>();
        rowMaxOld_ = vec_[0];
        rowMaxTile_ = vec_[32];
        rowMaxNew_ = vec_[64];
        rowSumOld_ = vec_[96];
        rowSumTile_ = vec_[128];
        rowAlpha_ = vec_[160];
        rowTmp_ = vec_[192];
        rowTmp2_ = vec_[224];
    }

    // Columns [validCols, KV_TILE_TOKENS) are not visible. Full invalid fractals
    // are overwritten with -inf; the partial fractal gets an additive 0/-inf
    // pattern. L1 operands are zeroed once at kernel start, so the arithmetic is
    // always finite + (-inf) = -inf.
    __aicore__ inline void ApplyTailMask(const AscendC::LocalTensor<float>& sUb, uint32_t validCols)
    {
        constexpr uint32_t totalFractals = S_TILE_ELEMS / NZ_FRACTAL_ELEMS; // 32
        const uint32_t fullFractals = validCols / 16U;
        const uint32_t tail = validCols % 16U;
        const uint32_t firstInvalid = fullFractals + (tail != 0U ? 1U : 0U);
        for (uint32_t f = firstInvalid; f < totalFractals; ++f) {
            AscendC::Duplicate(sUb[f * NZ_FRACTAL_ELEMS], NEG_INF_VALUE, static_cast<int32_t>(NZ_FRACTAL_ELEMS));
        }
        if (tail != 0U) {
            // A padded-NZ fractal is row-major: element index = m*16 + n. The visible
            // tail columns (n < tail) must be unmasked for EVERY row, so the 0 pattern
            // is written per row at m*16 (a single contiguous Duplicate only exempts
            // row 0 and masked all of rows 1..15, which fell back to uniform attention).
            AscendC::Duplicate(maskPat_, NEG_INF_VALUE, static_cast<int32_t>(NZ_FRACTAL_ELEMS));
            for (uint32_t m = 0; m < Q_ROWS_PAD; ++m) {
                AscendC::Duplicate(maskPat_[m * 16U], 0.0F, static_cast<int32_t>(tail));
            }
            AscendC::Add(sUb[fullFractals * NZ_FRACTAL_ELEMS], sUb[fullFractals * NZ_FRACTAL_ELEMS], maskPat_,
                         static_cast<int32_t>(NZ_FRACTAL_ELEMS));
        }
    }

    // exactMask: [kvHeads][G][U*blockY] int32, one word per union-list column,
    // bit `slot` (0..7) = visibility of that query token of the group. Masked
    // columns get +(-3e38) so a fully masked row underflows to P = 0.
    __aicore__ inline void ApplyExactMask(const AscendC::LocalTensor<float>& sUb, uint32_t columnNum,
                                          const AscendC::GlobalTensor<int32_t>& maskGm, uint32_t rowBase,
                                          uint32_t groupSize)
    {
        if (columnNum == 0U || groupSize == 0U || columnNum > EXACT_MASK_COLUMNS) {
            return;
        }
        // dav-m200 has no usable int32 shift/And/Compare chain for this bitmap
        // (And is 16-bit-only, ShiftLeft/ShiftRight did not behave as bit shifts
        // in the Stage-2 probe, and scalar Ands is not implemented for int32).
        // The per-slot predicate is therefore materialized with a bounded scalar
        // sweep: columnNum words x at most 2 slots per 16-row chunk. Stage 5 can
        // replace it once a vector bit-test path is proven on this target.
        // MTE bursts must be a multiple of 32 B: copy AlignUp(columnNum, 8) INT32
        // words (8 words = 32 B) and consume only the first columnNum valid columns.
        // The exactMask row capacity is 4104*4 = 16416 words, every list length is a
        // multiple of 4 and each tile base is 512-word aligned, so the aligned copy
        // never leaves the row (unionWordBuf_ reserves +8 words for the tail).
        const uint32_t alignedColumns = RoundUpU32(columnNum, 8U);
        AscendC::DataCopy(unionWords_, maskGm, static_cast<int32_t>(alignedColumns));
        GbsaArch20Sync::Mte2ToS();
        AscendC::Duplicate(unionNz_, 0.0F, static_cast<int32_t>(S_TILE_ELEMS));
        GbsaArch20Sync::StageBarrier();
        const uint32_t firstSlot = rowBase / groupSize;
        const uint32_t lastSlot = (rowBase + Q_ROWS_PAD - 1U) / groupSize;
        for (uint32_t slot = firstSlot; slot <= lastSlot && slot < 32U; ++slot) {
            for (uint32_t c = 0; c < columnNum; ++c) {
                const int32_t word = unionWords_.GetValue(static_cast<int32_t>(c));
                const bool masked = ((word >> slot) & 1) == 0;
                unionSlot_.SetValue(static_cast<int32_t>(c), masked ? EXACT_MASK_MIN_VALUE : 0.0F);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            for (uint32_t row = 0; row < Q_ROWS_PAD; ++row) {
                if (((rowBase + row) / groupSize) != slot) {
                    continue;
                }
                // src contiguous 512-float slot vector -> dst NZ row (stride 256).
                AscendC::DataCopy(unionNz_[row * 16U], unionSlot_,
                                  AscendC::DataCopyParams(static_cast<uint16_t>(KV_TILE_TOKENS / 16U), 2U, 0U, 30U));
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Add(sUb, sUb, unionNz_, static_cast<int32_t>(S_TILE_ELEMS));
    }

    __aicore__ inline void OnlineUpdate(const AscendC::LocalTensor<float>& sUb, const AscendC::LocalTensor<half>& pUb,
                                        bool clampMax)
    {
        constexpr uint32_t totalFractals = S_TILE_ELEMS / NZ_FRACTAL_ELEMS;
        constexpr int32_t rowElems = static_cast<int32_t>(Q_ROWS_PAD);
        // Tile row max: value_r at index 2r (vcmax pair layout).
        AscendC::Duplicate(rowMaxTile_, NEG_INF_VALUE, static_cast<int32_t>(2U * Q_ROWS_PAD));
        for (uint32_t f = 0; f < totalFractals; ++f) {
            AscendC::ReduceRepeat<AscendC::ReduceType::MAX>(rowTmp_, sUb[f * NZ_FRACTAL_ELEMS], rowElems,
                                                            static_cast<int32_t>(Q_ROWS_PAD), 1, 1, 2);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowTmp_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        }
        // m_new = max(m_old, tile_max); union clamps the max so that fully masked
        // rows produce exp(S - m) = 0 instead of exp(0) = 1.
        AscendC::Max(rowMaxNew_, rowMaxOld_, rowMaxTile_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        if (clampMax) {
            AscendC::Maxs(rowMaxNew_, rowMaxNew_, -1.0e30F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        }
        AscendC::Sub(rowAlpha_, rowMaxOld_, rowMaxNew_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Exp(rowAlpha_, rowAlpha_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        GbsaArch20Sync::StageBarrier();

        BroadcastRows(rowMaxNew_);
        AscendC::Sub(sUb, sUb, rowBcast_, static_cast<int32_t>(S_TILE_ELEMS));
        AscendC::Exp(sUb, sUb, static_cast<int32_t>(S_TILE_ELEMS));
        GbsaArch20Sync::StageBarrier();

        // Tile row sum at the same even lanes (vcadd one result per repeat).
        AscendC::Duplicate(rowSumTile_, 0.0F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        for (uint32_t f = 0; f < totalFractals; ++f) {
            AscendC::ReduceRepeat<AscendC::ReduceType::SUM>(rowTmp2_, sUb[f * NZ_FRACTAL_ELEMS], rowElems,
                                                            static_cast<int32_t>(Q_ROWS_PAD), 2, 1, 2);
            AscendC::Add(rowSumTile_, rowSumTile_, rowTmp2_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        }
        AscendC::Mul(rowSumOld_, rowSumOld_, rowAlpha_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Add(rowSumOld_, rowSumOld_, rowSumTile_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Muls(rowMaxOld_, rowMaxNew_, 1.0F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        GbsaArch20Sync::StageBarrier();

        AscendC::Cast(pUb, sUb, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(S_TILE_ELEMS));
        GbsaArch20Sync::StageBarrier();
    }

    // Broadcast 16 row scalars (even lanes of the interleaved vector) into the
    // padded NZ image: 32 column fractals of 512 fp32.
    __aicore__ inline void BroadcastRows(const AscendC::LocalTensor<float>& rowVec)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        constexpr uint64_t maskCount = static_cast<uint64_t>(Q_ROWS_PAD);
        constexpr uint8_t repeats = static_cast<uint8_t>(S_TILE_ELEMS / NZ_FRACTAL_ELEMS); // 32
        for (uint32_t r = 0; r < Q_ROWS_PAD; ++r) {
            const float value = rowVec.GetValue(static_cast<int32_t>(2U * r));
            AscendC::Duplicate(rowBcast_[r * 16U], value, maskCount, repeats, 1U, 32U);
        }
    }

    TPipe* pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vecBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bcastBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> finBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> unionWordBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> unionSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> unionNzBuf_;
    AscendC::LocalTensor<float> vec_;
    AscendC::LocalTensor<float> maskPat_;
    AscendC::LocalTensor<float> rowBcast_;
    AscendC::LocalTensor<float> finalRows_;
    AscendC::LocalTensor<int32_t> unionWords_;
    AscendC::LocalTensor<float> unionSlot_;
    AscendC::LocalTensor<float> unionNz_;
    AscendC::LocalTensor<float> rowMaxOld_;
    AscendC::LocalTensor<float> rowMaxTile_;
    AscendC::LocalTensor<float> rowMaxNew_;
    AscendC::LocalTensor<float> rowSumOld_;
    AscendC::LocalTensor<float> rowSumTile_;
    AscendC::LocalTensor<float> rowAlpha_;
    AscendC::LocalTensor<float> rowTmp_;
    AscendC::LocalTensor<float> rowTmp2_;
};

} // namespace GbsaKernelArch20

#endif // GBSA_ARCH20_SOFTMAX_H
