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
 * \file gbsa_arch20_rescale.h
 * \brief Vector stage 2 of the arch20 GBSA kernel: online O accumulation
 *        (O = O * alpha + O_tmp, padded NZ), final normalization by the running
 *        sum, fp16 store and Flash-Decoding partial outputs.
 *
 * Layout notes (see gbsa_arch20_softmax.h for the row-vector contract):
 *  - alpha / invL are contiguous 16-float row vectors; they are broadcast into
 *    the padded NZ image with one strided Duplicate per row (16 column fractals
 *    for O, i.e. repeat = 16).
 *  - Rows are stored with a single 2-D DataCopy per row: fp16 uses
 *    blockCount=16, blockLen=1 (32 B), srcGap=15, dstGap=0; fp32 partials use
 *    blockCount=16, blockLen=2 (64 B), srcGap=30, dstGap=0.
 *  - CAST_NONE only (E10). No DataCopyPad (E1); all stores are 32 B quantized.
 */
#ifndef GBSA_ARCH20_RESCALE_H
#define GBSA_ARCH20_RESCALE_H

#include "kernel_operator.h"
#include "gbsa_arch20_common.h"
#include "gbsa_arch20_sync.h"

namespace GbsaKernelArch20 {

class GbsaArch20Rescale {
public:
    __aicore__ inline void Init(TPipe* pipe)
    {
        pipe_ = pipe;
        pipe_->InitBuffer(oAccBuf_, O_TILE_ELEMS * sizeof(float));
        pipe_->InitBuffer(oOutBuf_, O_TILE_ELEMS * sizeof(half));
        pipe_->InitBuffer(alphaNzBuf_, O_TILE_ELEMS * sizeof(float));
        oAcc_ = oAccBuf_.Get<float>();
        oOut_ = oOutBuf_.Get<half>();
        alphaNz_ = alphaNzBuf_.Get<float>();
        // BeginTask() clears oAcc_ before every task/chunk, so Init() must not
        // spend a second full-tile clear + barrier on the first task.
    }

    __aicore__ inline void BeginTask()
    {
        AscendC::Duplicate(oAcc_, 0.0F, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // O_acc = O_acc * alpha + O_tmp. Both operands are padded NZ fp32 images.
    // The first tile copies O_tmp: O_acc starts at zeros and alpha is exactly 0,
    // so the generic path would also work, but the copy avoids 0 * NaN.
    __aicore__ inline void AccumulateFirst(const AscendC::LocalTensor<float>& oTmp)
    {
        AscendC::Muls(oAcc_, oTmp, 1.0F, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // `alphaVec` is softmax's interleaved 32-slot row vector (value at lane 2r).
    // Read the values directly into the NZ broadcast instead of compacting to a
    // contiguous 16-float vector first: saves one scalar UB round-trip, one
    // V->S/S->V pair, and one stage barrier per KV tile.
    __aicore__ inline void Accumulate(const AscendC::LocalTensor<float>& oTmp,
                                      const AscendC::LocalTensor<float>& alphaVec)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        constexpr uint64_t maskCount = static_cast<uint64_t>(Q_ROWS_PAD);
        constexpr uint8_t repeats = static_cast<uint8_t>(O_TILE_ELEMS / NZ_FRACTAL_ELEMS); // 16
        for (uint32_t r = 0; r < Q_ROWS_PAD; ++r) {
            const float value = alphaVec.GetValue(static_cast<int32_t>(2U * r));
            AscendC::Duplicate(alphaNz_[r * 16U], value, maskCount, repeats, 1U, 32U);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(oAcc_, oAcc_, alphaNz_, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::Add(oAcc_, oAcc_, oTmp, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // O_acc *= invL (row-wise, contiguous 16-float reciprocal from the softmax).
    __aicore__ inline void Normalize(const AscendC::LocalTensor<float>& invL)
    {
        BroadcastRowsToNz(invL);
        AscendC::Mul(oAcc_, oAcc_, alphaNz_, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Normalize O from softmax's interleaved 32-slot vector (value at lane 2r),
    // avoiding the contiguous compaction pass in FinalRows().
    __aicore__ inline void NormalizeInterleaved(const AscendC::LocalTensor<float>& invVec)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        constexpr uint64_t maskCount = static_cast<uint64_t>(Q_ROWS_PAD);
        constexpr uint8_t repeats = static_cast<uint8_t>(O_TILE_ELEMS / NZ_FRACTAL_ELEMS); // 16
        for (uint32_t r = 0; r < Q_ROWS_PAD; ++r) {
            const float value = invVec.GetValue(static_cast<int32_t>(2U * r));
            AscendC::Duplicate(alphaNz_[r * 16U], value, maskCount, repeats, 1U, 32U);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(oAcc_, oAcc_, alphaNz_, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // fp16 store of `rows` rows. Row r maps to
    //   baseOffset + (r / groupSize) * tokenStride + (r % groupSize) * headStride.
    // Mode A uses groupSize == rows and tokenStride == headStride (consecutive
    // TND heads); union uses the packed [token][head] row order.
    __aicore__ inline void StoreRows(const AscendC::GlobalTensor<half>& gO, uint64_t baseOffset, uint64_t tokenStride,
                                     uint64_t headStride, uint32_t groupSize, uint32_t rows)
    {
        AscendC::Cast(oOut_, oAcc_, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(O_TILE_ELEMS));
        GbsaArch20Sync::VToMte3();
        for (uint32_t row = 0; row < rows; ++row) {
            const uint64_t offset = baseOffset + static_cast<uint64_t>(row / groupSize) * tokenStride +
                                    static_cast<uint64_t>(row % groupSize) * headStride;
            AscendC::DataCopy(gO[offset], oOut_[row * 16U],
                              AscendC::DataCopyParams(static_cast<uint16_t>(HEAD_DIM / 16U), 1U, 15U, 0U));
        }
        GbsaArch20Sync::StageBarrier();
    }

    __aicore__ inline void StoreEmpty(const AscendC::GlobalTensor<half>& gO, uint64_t baseOffset, uint64_t tokenStride,
                                      uint64_t headStride, uint32_t groupSize, uint32_t rows)
    {
        AscendC::Duplicate(oAcc_, 0.0F, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();
        StoreRows(gO, baseOffset, tokenStride, headStride, groupSize, rows);
    }

    // Flash-Decoding partial: normalized fp32 O rows plus the per-row
    // m + ln(l) partial LSE (both written by ascending partialTask).
    __aicore__ inline void StorePartial(const AscendC::GlobalTensor<float>& gPartialO,
                                        const AscendC::GlobalTensor<float>& gPartialLse, uint64_t partialOOffset,
                                        uint64_t partialLseOffset, const AscendC::LocalTensor<float>& lseVec,
                                        uint32_t rows)
    {
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::DataCopy(gPartialO[partialOOffset + static_cast<uint64_t>(row) * HEAD_DIM], oAcc_[row * 16U],
                              AscendC::DataCopyParams(static_cast<uint16_t>(HEAD_DIM / 16U), 2U, 30U, 0U));
        }
        // Both stores use the MTE3 pipe in order; only the final barrier is needed
        // to keep a following task from overwriting oAcc_/lseVec before MTE3 reads.
        const uint32_t lseCount = RoundUpU32(rows, 8U);
        AscendC::DataCopy(gPartialLse[partialLseOffset], lseVec, static_cast<int32_t>(lseCount));
        GbsaArch20Sync::StageBarrier();
    }

    __aicore__ inline void WriteNeutralPartial(const AscendC::GlobalTensor<float>& gPartialO,
                                               const AscendC::GlobalTensor<float>& gPartialLse, uint64_t partialOOffset,
                                               uint64_t partialLseOffset, uint32_t rows)
    {
        AscendC::Duplicate(oAcc_, 0.0F, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::LocalTensor<float> neutral = alphaNz_; // scratch: first `rows` floats
        AscendC::Duplicate(neutral, NEG_INF_VALUE, static_cast<int32_t>(RoundUpU32(rows, 8U)));
        GbsaArch20Sync::VToMte3();
        StorePartial(gPartialO, gPartialLse, partialOOffset, partialLseOffset, neutral, rows);
    }

private:
    // rowVec (contiguous 16 rows) -> padded NZ image over O's 16 column fractals.
    __aicore__ inline void BroadcastRowsToNz(const AscendC::LocalTensor<float>& rowVec)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        constexpr uint64_t maskCount = static_cast<uint64_t>(Q_ROWS_PAD);
        constexpr uint8_t repeats = static_cast<uint8_t>(O_TILE_ELEMS / NZ_FRACTAL_ELEMS); // 16
        // One column fractal of the padded NZ image is 16x16 elements = 256 floats =
        // 32 32-byte blocks, so the repeat stride must be 32 blocks (the probe-proven
        // contract also used by gbsa_arch20_softmax.h BroadcastRows). A stride of 16
        // only covered the first fractal and left the rest of the alpha image
        // uninitialized, which zeroed/scaled the upper O columns after Normalize.
        for (uint32_t r = 0; r < Q_ROWS_PAD; ++r) {
            const float value = rowVec.GetValue(static_cast<int32_t>(r));
            AscendC::Duplicate(alphaNz_[r * 16U], value, maskCount, repeats, 1U, 32U);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    TPipe* pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oAccBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oOutBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> alphaNzBuf_;
    AscendC::LocalTensor<float> oAcc_;
    AscendC::LocalTensor<half> oOut_;
    AscendC::LocalTensor<float> alphaNz_;
};

} // namespace GbsaKernelArch20

#endif // GBSA_ARCH20_RESCALE_H
