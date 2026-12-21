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
        pipe_->InitBuffer(unionLowBuf_, EXACT_MASK_COLUMNS * sizeof(int16_t));
        pipe_->InitBuffer(unionAndBuf_, EXACT_MASK_COLUMNS * sizeof(int16_t));
        pipe_->InitBuffer(unionConstBuf_, EXACT_MASK_COLUMNS * sizeof(int16_t));
        pipe_->InitBuffer(unionHalfBuf_, EXACT_MASK_COLUMNS * sizeof(half));
        unionWords_ = unionWordBuf_.Get<int32_t>();
        unionSlot_ = unionSlotBuf_.Get<float>();
        unionNz_ = unionNzBuf_.Get<float>();
        unionLow_ = unionLowBuf_.Get<int16_t>();
        unionAnd_ = unionAndBuf_.Get<int16_t>();
        unionConst_ = unionConstBuf_.Get<int16_t>();
        unionHalf_ = unionHalfBuf_.Get<half>();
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
        const uint32_t activeColumns = RoundUpU32(validCols, 16U);
        const uint32_t activeFractals = activeColumns / 16U;
        const uint32_t activeElems = activeColumns * Q_ROWS_PAD;
        AscendC::Muls(sUb, sUb, scale, static_cast<int32_t>(activeElems));
        ApplyTailMask(sUb, validCols);
        AscendC::PipeBarrier<PIPE_V>();
        OnlineUpdate(sUb, pUb, activeFractals, activeElems, false);
    }

    // Mode B (union): scale + exactMask (+ tail mask) + online softmax.
    // `maskGm` is the exactMask base for this (kvHead, group) at the tile's first
    // column; slot(row) = (rowBase + row) / groupSize.
    __aicore__ inline void ProcessUnion(const AscendC::LocalTensor<float>& sUb, const AscendC::LocalTensor<half>& pUb,
                                        uint32_t validCols, float scale, const AscendC::GlobalTensor<int32_t>& maskGm,
                                        uint32_t rowBase, uint32_t groupSize)
    {
        const uint32_t activeColumns = RoundUpU32(validCols, 16U);
        const uint32_t activeFractals = activeColumns / 16U;
        const uint32_t activeElems = activeColumns * Q_ROWS_PAD;
        AscendC::Muls(sUb, sUb, scale, static_cast<int32_t>(activeElems));
        ApplyExactMask(sUb, validCols, maskGm, rowBase, groupSize);
        ApplyTailMask(sUb, validCols);
        AscendC::PipeBarrier<PIPE_V>();
        OnlineUpdate(sUb, pUb, activeFractals, activeElems, true);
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

    // Interleaved reciprocal of the running sum at the even lanes (value_r at 2r).
    // Avoids the scalar compaction when the caller can read the even lanes directly.
    __aicore__ inline const AscendC::LocalTensor<float>& InvSumInterleaved()
    {
        AscendC::Maxs(rowTmp2_, rowSumOld_, ROW_SCALE_EPS, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Duplicate(rowTmp_, 1.0F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Div(rowTmp_, rowTmp_, rowTmp2_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Muls(rowTmp2_, rowSumOld_, 1.0e30F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Min(rowTmp_, rowTmp_, rowTmp2_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        return rowTmp_;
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

    // Only a partial 16-column fractal needs a tail mask: its columns [tail, 16)
    // are invalid and must become -inf before exp. Complete invalid fractals
    // beyond activeFractals are never touched by reductions/exp/cast; OnlineUpdate
    // zeros P's invalid tail explicitly so PV still sees 512 zero-padded columns.
    __aicore__ inline void ApplyTailMask(const AscendC::LocalTensor<float>& sUb, uint32_t validCols)
    {
        const uint32_t fullFractals = validCols / 16U;
        const uint32_t tail = validCols % 16U;
        if (tail != 0U) {
            // A padded-NZ fractal is row-major: element index = m*16 + n. The visible
            // tail columns (n < tail) must be unmasked for EVERY row, so the 0 pattern
            // is written per row at m*16 (a single contiguous Duplicate only exempts
            // row 0 and masked all of rows 1..15, which fell back to uniform attention).
            AscendC::Duplicate(maskPat_, NEG_INF_VALUE, static_cast<int32_t>(NZ_FRACTAL_ELEMS));
            // One repeated Duplicate writes the visible-tail zero prefix of every
            // row (row stride 16 floats = 2 blocks), replacing 16 scalar-loop calls.
            AscendC::Duplicate(maskPat_, 0.0F, static_cast<uint64_t>(tail), static_cast<uint8_t>(Q_ROWS_PAD),
                               1U, 2U);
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
        // Vector bit-test path: the mask word value is <= 0xFF, so casting the
        // int32 words to int16 is exact; one 16-bit And keeps only bit `slot`,
        // then int16 -> half -> float gives 0 or 2^slot, which scales exactly
        // to 0 (visible) or EXACT_MASK_MIN_VALUE (masked).
        // MTE bursts must be a multiple of 32 B: copy AlignUp(columnNum, 8) INT32
        // words (8 words = 32 B) and consume only the first columnNum valid columns.
        // The exactMask row capacity is 4104*4 = 16416 words, every list length is a
        // multiple of 4 and each tile base is 512-word aligned, so the aligned copy
        // never leaves the row (unionWordBuf_ reserves +8 words for the tail).
        const uint32_t alignedColumns = RoundUpU32(columnNum, 8U);
        // Only the column fractals that contain visible columns need exactMask
        // work; ApplyTailMask overwrites the remaining fractals/columns with -inf.
        const uint32_t activeColumns = RoundUpU32(columnNum, 16U);
        const uint32_t activeFractals = activeColumns / 16U;
        AscendC::DataCopy(unionWords_, maskGm, static_cast<int32_t>(alignedColumns));
        GbsaArch20Sync::Mte2ToV();
        AscendC::Cast(unionLow_, unionWords_, AscendC::RoundMode::CAST_NONE, activeColumns);
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t firstSlot = rowBase / groupSize;
        const uint32_t lastSlot = (rowBase + Q_ROWS_PAD - 1U) / groupSize;
        // Every row of the 16-row chunk is overwritten by the slot data copies when
        // all its slot indices are < 8; only chunks reaching beyond the 8-slot
        // bitmap (groupSize=1 padded rows) need the full-image zero fill.
        if (lastSlot >= 8U) {
            AscendC::Duplicate(unionNz_, 0.0F, static_cast<int32_t>(S_TILE_ELEMS));
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t slot = firstSlot; slot <= lastSlot && slot < 8U; ++slot) {
            const int16_t bitValue = static_cast<int16_t>(1U << slot);
            float invBitValue = 1.0F;
            for (uint32_t s = 0U; s < slot; ++s) {
                invBitValue *= 0.5F;
            }
            AscendC::Duplicate(unionConst_, bitValue, static_cast<int32_t>(activeColumns));
            AscendC::And(unionAnd_, unionLow_, unionConst_, static_cast<int32_t>(activeColumns));
            AscendC::Cast(unionHalf_, unionAnd_, AscendC::RoundMode::CAST_NONE, activeColumns);
            AscendC::Cast(unionSlot_, unionHalf_, AscendC::RoundMode::CAST_NONE, activeColumns);
            AscendC::Muls(unionSlot_, unionSlot_, (-EXACT_MASK_MIN_VALUE) * invBitValue,
                          static_cast<int32_t>(activeColumns));
            AscendC::Adds(unionSlot_, unionSlot_, EXACT_MASK_MIN_VALUE, static_cast<int32_t>(activeColumns));
            AscendC::PipeBarrier<PIPE_V>();
            const uint32_t slotRowStart = slot * groupSize;
            const uint32_t slotRowEnd = slotRowStart + groupSize;
            const uint32_t rowBegin = slotRowStart > rowBase ? (slotRowStart - rowBase) : 0U;
            const uint32_t rowEnd =
                slotRowEnd > rowBase ? MinU32(Q_ROWS_PAD, slotRowEnd - rowBase) : 0U;
            for (uint32_t row = rowBegin; row < rowEnd; ++row) {
                // src contiguous slot vector -> dst NZ row (stride 256).
                AscendC::DataCopy(unionNz_[row * 16U], unionSlot_,
                                  AscendC::DataCopyParams(static_cast<uint16_t>(activeFractals), 2U, 0U, 30U));
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Add(sUb, sUb, unionNz_, static_cast<int32_t>(activeColumns * Q_ROWS_PAD));
    }

    __aicore__ inline void OnlineUpdate(const AscendC::LocalTensor<float>& sUb, const AscendC::LocalTensor<half>& pUb,
                                        uint32_t activeFractals, uint32_t activeElems, bool clampMax)
    {
        constexpr uint32_t groupFractals = 8U;
        constexpr int32_t rowElems = static_cast<int32_t>(Q_ROWS_PAD);
        constexpr int32_t rowPairs = static_cast<int32_t>(2U * Q_ROWS_PAD);
        constexpr int32_t groupChunks = static_cast<int32_t>(groupFractals * Q_ROWS_PAD);
        const uint32_t fullGroups = activeFractals / groupFractals;
        // Tile row max: value_r at index 2r (vcmax pair layout). Batch eight
        // column fractals (128 row chunks) per vcmax call; rowBcast_ is free
        // scratch here and gets overwritten by BroadcastRows below.
        AscendC::Duplicate(rowMaxTile_, NEG_INF_VALUE, rowPairs);
        for (uint32_t g = 0U; g < fullGroups; ++g) {
            const uint32_t baseF = g * groupFractals;
            AscendC::WholeReduceMax(rowBcast_, sUb[baseF * NZ_FRACTAL_ELEMS], rowElems, groupChunks, 1, 1, 2);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[0], rowPairs);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[32], rowPairs);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[64], rowPairs);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[96], rowPairs);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[128], rowPairs);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[160], rowPairs);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[192], rowPairs);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowBcast_[224], rowPairs);
        }
        for (uint32_t f = fullGroups * groupFractals; f < activeFractals; ++f) {
            AscendC::WholeReduceMax(rowTmp_, sUb[f * NZ_FRACTAL_ELEMS], rowElems,
                                    static_cast<int32_t>(Q_ROWS_PAD), 1, 1, 2);
            AscendC::Max(rowMaxTile_, rowMaxTile_, rowTmp_, rowPairs);
        }
        // m_new = max(m_old, tile_max); union clamps the max so that fully masked
        // rows produce exp(S - m) = 0 instead of exp(0) = 1.
        AscendC::Max(rowMaxNew_, rowMaxOld_, rowMaxTile_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        if (clampMax) {
            AscendC::Maxs(rowMaxNew_, rowMaxNew_, -1.0e30F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        }
        AscendC::Sub(rowAlpha_, rowMaxOld_, rowMaxNew_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Exp(rowAlpha_, rowAlpha_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        // BroadcastRows starts with a V->S event, which orders the scalar reads of
        // rowMaxNew_ after the vector Max/Exp above; no full stage barrier needed.
        BroadcastRows(rowMaxNew_, activeFractals);
        AscendC::Sub(sUb, sUb, rowBcast_, static_cast<int32_t>(activeElems));
        AscendC::Exp(sUb, sUb, static_cast<int32_t>(activeElems));
        AscendC::PipeBarrier<PIPE_V>();

        // Tile row sum at the same even lanes (vcadd one result per repeat).
        // Batch eight column fractals per vcadd call, matching the max path.
        AscendC::Duplicate(rowSumTile_, 0.0F, rowPairs);
        for (uint32_t g = 0U; g < fullGroups; ++g) {
            const uint32_t baseF = g * groupFractals;
            AscendC::WholeReduceSum(rowBcast_, sUb[baseF * NZ_FRACTAL_ELEMS], rowElems, groupChunks, 2, 1, 2);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[0], rowPairs);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[32], rowPairs);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[64], rowPairs);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[96], rowPairs);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[128], rowPairs);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[160], rowPairs);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[192], rowPairs);
            AscendC::Add(rowSumTile_, rowSumTile_, rowBcast_[224], rowPairs);
        }
        for (uint32_t f = fullGroups * groupFractals; f < activeFractals; ++f) {
            AscendC::WholeReduceSum(rowTmp2_, sUb[f * NZ_FRACTAL_ELEMS], rowElems,
                                    static_cast<int32_t>(Q_ROWS_PAD), 2, 1, 2);
            AscendC::Add(rowSumTile_, rowSumTile_, rowTmp2_, rowPairs);
        }
        AscendC::Mul(rowSumOld_, rowSumOld_, rowAlpha_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Add(rowSumOld_, rowSumOld_, rowSumTile_, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::Muls(rowMaxOld_, rowMaxNew_, 1.0F, static_cast<int32_t>(2U * Q_ROWS_PAD));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(pUb, sUb, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(activeElems));
        // P's invalid tail is not relayed; LoadPFromGm keeps P L1's tail zero.
        // Callers immediately issue VToMte3() before reading pUb_ via MTE3.
    }

    // Broadcast 16 row scalars (even lanes of the interleaved vector) into the
    // active column fractals of the padded NZ image.
    __aicore__ inline void BroadcastRows(const AscendC::LocalTensor<float>& rowVec, uint32_t activeFractals)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        constexpr uint64_t maskCount = static_cast<uint64_t>(Q_ROWS_PAD);
        const uint8_t repeats = static_cast<uint8_t>(activeFractals);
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> unionLowBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> unionAndBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> unionConstBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> unionHalfBuf_;
    AscendC::LocalTensor<float> vec_;
    AscendC::LocalTensor<float> maskPat_;
    AscendC::LocalTensor<float> rowBcast_;
    AscendC::LocalTensor<float> finalRows_;
    AscendC::LocalTensor<int32_t> unionWords_;
    AscendC::LocalTensor<float> unionSlot_;
    AscendC::LocalTensor<float> unionNz_;
    AscendC::LocalTensor<int16_t> unionLow_;
    AscendC::LocalTensor<int16_t> unionAnd_;
    AscendC::LocalTensor<int16_t> unionConst_;
    AscendC::LocalTensor<half> unionHalf_;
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
