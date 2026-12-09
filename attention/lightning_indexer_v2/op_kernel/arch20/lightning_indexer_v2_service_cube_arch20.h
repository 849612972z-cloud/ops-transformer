/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LIGHTNING_INDEXER_V2_SERVICE_CUBE_ARCH20_H
#define LIGHTNING_INDEXER_V2_SERVICE_CUBE_ARCH20_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lightning_indexer_v2_copy_compat_arch20.h"

namespace LIV2Arch20 {
using namespace AscendC;

using LiV2Arch20Matmul = Matmul<
    MatmulType<TPosition::TSCM, CubeFormat::NZ, half, false>,
    MatmulType<TPosition::TSCM, CubeFormat::NZ, half, true>,
    MatmulType<TPosition::VECIN, CubeFormat::NZ, float>>;

class LiV2Arch20Cube {
public:
    __aicore__ inline void Init(TPipe* pipe, const GlobalTensor<half>& query,
                                const GlobalTensor<half>& key, const void* tiling,
                                uint32_t physicalBlockNum, uint32_t blockSize,
                                uint32_t maxBlockNumPerBatch, uint32_t keyStride0)
    {
        pipe_ = pipe;
        queryGm_ = query;
        keyGm_ = key;
        tiling_ = reinterpret_cast<const TCubeTiling*>(tiling);
        physicalBlockNum_ = physicalBlockNum;
        blockSize_ = blockSize;
        maxBlockNumPerBatch_ = maxBlockNumPerBatch;
        keyPageStride_ = keyStride0 == 0U ? blockSize * 128U : keyStride0;
        pipe_->InitBuffer(queryL1Buf_, 128U * 128U * sizeof(half));
        pipe_->InitBuffer(keyL1Buf_, 128U * 128U * sizeof(half));
        pipe_->InitBuffer(nd2nzTmpBuf_, 8192U);
        queryL1_ = queryL1Buf_.Get<half>();
        keyL1_ = keyL1Buf_.Get<half>();
        (void)nd2nzTmpBuf_.Get<uint8_t>();
    }

    __aicore__ inline void StageQuery(uint32_t globalRowStart, uint32_t qRows)
    {
        // D-30 fix: the per-segment mm.End() is gone, so the previous segment's
        // MTE1 may still be reading queryL1_. Drain all pipes before overwriting.
        PipeBarrier<PIPE_ALL>();
        // Register the high-level Matmul exactly once per core. A second
        // REGIST_MATMUL_OBJ/mm.Init on dav-m200 leaves an unconsumed HardEvent
        // token that hangs the next kernel on this core (D-29 probe: mode 79
        // vs 80; D-30 validation).
        EnsureMatmulRegistered();
        const uint32_t m = qRows * 4U;
        const uint32_t mAligned = (m + 15U) / 16U * 16U;
        qRows_ = qRows;
        const uint64_t queryOffset = static_cast<uint64_t>(globalRowStart) * 4U * 128U;
        DataCopy(queryL1_, queryGm_[queryOffset],
                 Nd2NzParams{1U, static_cast<uint16_t>(m), 128U, 0U, 128U,
                             static_cast<uint16_t>(mAligned), 1U, 0U});
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    // On dav-m200 the high-level Matmul object must be Init'ed on every core
    // before the kernel returns: a constructed-but-uninitialized Matmul object
    // leaves the task hanging (aicore timeout 507014). Cores that never run a
    // q-tile do not reach StageQuery, so they perform the same one-shot
    // registration here (no Iterate/GetTensorC/End follows).
    __aicore__ inline void EnsureMatmulRegistered()
    {
        if (!matmulRegistered_) {
            REGIST_MATMUL_OBJ(pipe_, GetSysWorkSpacePtr(), mm_, tiling_);
            matmulRegistered_ = true;
        }
    }

    __aicore__ inline void Finish()
    {
        mm_.End();
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputeCube(const LocalTensor<int32_t>& pageTable,
                                       uint32_t groupStart, uint32_t validGroups,
                                       const LocalTensor<float>& cUb)
    {
        // The op is compiled with --cce-auto-sync=off: the compiler does not
        // insert cross-pipe dependencies. Drain the previous cube's V reads of
        // cUb (and every other pipe) before this cube's K staging and C write
        // reuse the L1/L0C/UB regions; otherwise cubes 1..3 produce zero C.
        PipeBarrier<PIPE_ALL>();
        // D-30 fix 3: the Matmul consumes ONE [N=tileN, D=128] NZ tile. With
        // blockSize != 128 a cube spans multiple pages; every chunk must be
        // placed inside that single NZ tile (dst offset loaded/16*256 elements,
        // dstNzC0Stride = tile N-aligned height in C0_SIZE=16-half units), not
        // staged as an independent NZ block per chunk.
        const uint32_t tileN = (validGroups + 15U) / 16U * 16U;
        uint32_t loaded = 0;
        while (loaded < validGroups) {
            const uint32_t logicalGroup = groupStart + loaded;
            const uint32_t logicalPage = logicalGroup / blockSize_;
            const uint32_t pageOffset = logicalGroup % blockSize_;
            if (logicalPage >= maxBlockNumPerBatch_) {
                LiV2Fatal();
            }
            const int32_t physicalPage = pageTable.GetValue(logicalPage);
            if (physicalPage < 0 || static_cast<uint32_t>(physicalPage) >= physicalBlockNum_) {
                LiV2Fatal();
            }
            uint32_t chunk = validGroups - loaded;
            const uint32_t pageRemaining = blockSize_ - pageOffset;
            chunk = chunk < pageRemaining ? chunk : pageRemaining;
            const uint64_t keyOffset =
                static_cast<uint64_t>(physicalPage) * keyPageStride_ + static_cast<uint64_t>(pageOffset) * 128U;
            // [group,D] is staged into the single NZ operand; SetTensorB(true)
            // below performs the Q * K^T interpretation. dstNzC0Stride = tileN.
            DataCopy(keyL1_[loaded * 16U], keyGm_[keyOffset],
                     Nd2NzParams{1U, static_cast<uint16_t>(chunk), 128U, 0U, 128U,
                                 static_cast<uint16_t>(tileN), 1U, 0U});
            loaded += chunk;
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

        mm_.SetOrgShape(128, 128, 128, 128);
        mm_.SetTail(qRows_ * 4U, validGroups, 128U);
        mm_.SetTensorA(queryL1_, false);
        mm_.SetTensorB(keyL1_, true);
        mm_.Iterate();
        mm_.GetTensorC<true>(cUb, 0, true);
        PipeBarrier<PIPE_ALL>();
        Relu(cUb, cUb, 128U * 128U);
        PipeBarrier<PIPE_V>();
    }

private:
    TPipe* pipe_ = nullptr;
    GlobalTensor<half> queryGm_;
    GlobalTensor<half> keyGm_;
    const TCubeTiling* tiling_ = nullptr;
    uint32_t physicalBlockNum_ = 0;
    uint32_t blockSize_ = 0;
    uint32_t maxBlockNumPerBatch_ = 0;
    uint32_t keyPageStride_ = 0;
    uint32_t qRows_ = 0;
    bool matmulRegistered_ = false;
    TBuf<TPosition::A1> queryL1Buf_;
    TBuf<TPosition::B1> keyL1Buf_;
    TBuf<TPosition::VECCALC> nd2nzTmpBuf_;
    LocalTensor<half> queryL1_;
    LocalTensor<half> keyL1_;
    LiV2Arch20Matmul mm_;
};

} // namespace LIV2Arch20
#endif // LIGHTNING_INDEXER_V2_SERVICE_CUBE_ARCH20_H
