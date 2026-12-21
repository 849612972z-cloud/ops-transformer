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
 * \file generic_block_sparse_attention_fd_combine_arch20.h
 * \brief Deterministic Flash-Decoding partial combine for the arch20 GBSA kernel.
 *
 * Determinism: partials are accumulated in strictly ascending `partialStart`
 * order, one combine task per core, no atomics, no cross-core merge of the same
 * output row. This satisfies the by-construction determinism rule.
 *
 * Layout of the partial buffers (written by GbsaArch20Rescale):
 *   partialO  : [partialTask][groupSize][HEAD_DIM] fp32, row stride HEAD_DIM
 *   partialLse: [partialTask][fdLseSubStride] fp32 (m + ln(l)), 32 B quantized
 * The arch22 2-sub-block LSE split is not used here (fuse cores report
 * GetSubBlockNum() == 1); only the first stride of each partial slot is touched.
 */
#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_FD_COMBINE_ARCH20_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_FD_COMBINE_ARCH20_H

#include "kernel_operator.h"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "gbsa_arch20_common.h"
#include "gbsa_arch20_sync.h"

namespace GbsaKernelArch20 {

class GbsaFdCombineArch20 {
public:
    static constexpr uint32_t MAX_SPLIT = GbsaMetadata::MAX_DECODE_CORE_NUM;
    // The arch20 fuse-core path has one vector sub-block and therefore one LSE
    // slice of up to Q_ROWS_PAD (16) rows per partial task; the arch22 two-sub-block
    // split does not apply here (see gbsa_arch20_sync.h / kernel header).
    static constexpr uint32_t LSE_ROW_PAD = Q_ROWS_PAD;

    __aicore__ inline void Init(TPipe* pipe)
    {
        pipe_ = pipe;
        pipe_->InitBuffer(oAccBuf_, O_TILE_ELEMS * sizeof(float));
        pipe_->InitBuffer(oTmpBuf_, O_TILE_ELEMS * sizeof(float));
        pipe_->InitBuffer(oOutBuf_, O_TILE_ELEMS * sizeof(half));
        pipe_->InitBuffer(matBuf_, 2U * Q_ROWS_PAD * LSE_ROW_PAD * sizeof(float));
        pipe_->InitBuffer(lseTmpBuf_, LSE_ROW_PAD * sizeof(float));
        pipe_->InitBuffer(scalarBuf_, 8U * sizeof(float));
        oAcc_ = oAccBuf_.Get<float>();
        oTmp_ = oTmpBuf_.Get<float>();
        oOut_ = oOutBuf_.Get<half>();
        lseMat_ = matBuf_.Get<float>();       // [row][split]
        weightMat_ = lseMat_[Q_ROWS_PAD * LSE_ROW_PAD];
        lseTmp_ = lseTmpBuf_.Get<float>();
        scalar_ = scalarBuf_.Get<float>();
    }

    // `coreIdx` handles combine task `coreIdx` only (combineTaskNum <= 8).
    template <class CuSeqTensor, class SeqUsedTensor, class SchedulePtr>
    __aicore__ inline void Run(SchedulePtr meta, const GbsaTilingArch20* tilingData,
                               AscendC::GlobalTensor<float>& gPartialLse, AscendC::GlobalTensor<float>& gPartialO,
                               AscendC::GlobalTensor<half>& gO, CuSeqTensor& gCuSeqLengths, SeqUsedTensor& gSeqUsedQ,
                               bool hasSeqUsedQ, uint32_t coreIdx)
    {
        const uint32_t combineTaskNum = static_cast<uint32_t>(meta->combineTaskNum);
        if (coreIdx >= combineTaskNum) {
            return;
        }
        const uint32_t groupSize = tilingData->groupSize;
        const uint32_t headDim = tilingData->embeddingSize;
        const uint32_t fdLseSubStride = tilingData->fdLseSubStride;
        const uint32_t rows = MinU32(groupSize, Q_ROWS_PAD);

        const auto& schedule = meta->combineSchedules[coreIdx];
        const uint32_t baseTask = static_cast<uint32_t>(schedule.baseTask);
        const uint32_t splitCount = MinU32(static_cast<uint32_t>(schedule.partialCount), MAX_SPLIT);
        const uint32_t firstPartial = static_cast<uint32_t>(schedule.partialStart);

        uint32_t qStorageToken = 0U;
        uint32_t qTokenInBatch = 0U;
        uint32_t batchIdx = 0U;
        uint32_t kvHead = 0U;
        if (!GsaFd::DecodeTaskStorage(baseTask, tilingData->kvHeads, tilingData->batch, gCuSeqLengths, gSeqUsedQ,
                                      hasSeqUsedQ, qStorageToken, qTokenInBatch, batchIdx, kvHead)) {
            return;
        }

        PrepareWeights(gPartialLse, firstPartial, splitCount, fdLseSubStride, rows);
        // weightMat_ was written by the vector pipe; wait before scalar reads below.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        AscendC::Duplicate(oAcc_, 0.0F, static_cast<int32_t>(O_TILE_ELEMS));
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t split = 0; split < splitCount; ++split) {
            const uint64_t partialOOffset = static_cast<uint64_t>(firstPartial + split) * groupSize * headDim;
            AscendC::DataCopy(oTmp_, gPartialO[partialOOffset], static_cast<int32_t>(rows * headDim));
            GbsaArch20Sync::Mte2ToV();
            for (uint32_t row = 0; row < rows; ++row) {
                const float weight = weightMat_.GetValue(static_cast<int32_t>(row * LSE_ROW_PAD + split));
                AscendC::Muls(oTmp_[row * headDim], oTmp_[row * headDim], weight, static_cast<int32_t>(headDim));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(oAcc_, oAcc_, oTmp_, static_cast<int32_t>(rows * headDim));
            // Next split's MTE2 load overwrites oTmp_; order it after the vector Add read.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        AscendC::Cast(oOut_, oAcc_, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(O_TILE_ELEMS));
        GbsaArch20Sync::VToMte3();

        const uint64_t baseOutputOffset =
            TensorOffsetTnd(qStorageToken, kvHead * groupSize, tilingData->numHeads, headDim);
        const uint64_t headStride = headDim;
        // The combine accumulator is a plain row-major [row][headDim] image (the
        // partial O is read/written row-major), so each row is one contiguous copy.
        // The padded-NZ indexing of GbsaArch20Rescale::StoreRows does not apply here:
        // reusing it read the row-major buffer as NZ and left columns >= 128 stale.
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::DataCopy(gO[baseOutputOffset + static_cast<uint64_t>(row) * headStride], oOut_[row * headDim],
                              static_cast<int32_t>(headDim));
        }
        GbsaArch20Sync::StageBarrier();
    }

private:
    // Build weightMat_[row][split] = exp(lse[s][row] - max_s lse) / sum_s exp(...).
    // lseMat_ is [row][split] built with scalar moves from the [split][row] GM
    // layout; the per-row softmax then runs on contiguous 8-float vectors.
    __aicore__ inline void PrepareWeights(const AscendC::GlobalTensor<float>& gPartialLse, uint32_t firstPartial,
                                          uint32_t splitCount, uint32_t fdLseSubStride, uint32_t rows)
    {
        AscendC::Duplicate(lseMat_, NEG_INF_VALUE,
                           static_cast<int32_t>(Q_ROWS_PAD * LSE_ROW_PAD));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t split = 0; split < splitCount; ++split) {
            // One partial slot holds RoundUp(rows, 8) LSE floats (rows <= 16 on arch20).
            AscendC::DataCopy(lseTmp_, gPartialLse[static_cast<uint64_t>(firstPartial + split) * fdLseSubStride],
                              static_cast<int32_t>(RoundUpU32(rows, 8U)));
            GbsaArch20Sync::Mte2ToS();
            for (uint32_t row = 0; row < rows; ++row) {
                lseMat_.SetValue(static_cast<int32_t>(row * LSE_ROW_PAD + split),
                                 lseTmp_.GetValue(static_cast<int32_t>(row)));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        for (uint32_t row = 0; row < rows; ++row) {
            const int32_t base = static_cast<int32_t>(row * LSE_ROW_PAD);
            AscendC::WholeReduceMax(scalar_, lseMat_[base], static_cast<int32_t>(splitCount),
                                                            1, 1, 1, 1);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const float rowMax = scalar_.GetValue(0);
            AscendC::Adds(lseMat_[base], lseMat_[base], -rowMax, static_cast<int32_t>(splitCount));
            AscendC::Exp(lseMat_[base], lseMat_[base], static_cast<int32_t>(splitCount));
            AscendC::WholeReduceSum(scalar_, lseMat_[base], static_cast<int32_t>(splitCount),
                                                            1, 1, 1, 1);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const float rowSum = scalar_.GetValue(0);
            const float invSum = rowSum != 0.0F ? 1.0F / rowSum : 0.0F;
            AscendC::Muls(weightMat_[base], lseMat_[base], invSum, static_cast<int32_t>(splitCount));
        }
    }

    TPipe* pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oAccBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oTmpBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oOutBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> matBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lseTmpBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf_;
    AscendC::LocalTensor<float> oAcc_;
    AscendC::LocalTensor<float> oTmp_;
    AscendC::LocalTensor<half> oOut_;
    AscendC::LocalTensor<float> lseMat_;
    AscendC::LocalTensor<float> weightMat_;
    AscendC::LocalTensor<float> lseTmp_;
    AscendC::LocalTensor<float> scalar_;
};

} // namespace GbsaKernelArch20

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_FD_COMBINE_ARCH20_H
