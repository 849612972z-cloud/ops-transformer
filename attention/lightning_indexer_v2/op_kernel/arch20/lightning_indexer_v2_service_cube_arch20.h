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
        // Stage-6 Round 3: up to 512 K groups per cube (512 * 128 fp16 NZ = 128 KiB
        // in B1; total explicit L1 = 32 KiB A1 + 128 KiB B1 << 1 MiB).
        pipe_->InitBuffer(keyL1Buf_, 512U * 128U * sizeof(half));
        queryL1_ = queryL1Buf_.Get<half>();
        keyL1_ = keyL1Buf_.Get<half>();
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
        // Stage-6 Round 3: plain GM->L1 DMA (copy_gm_to_cbuf) per 16-wide K
        // fractal into [8][mAligned][16] NZ, replacing 310P's software-emulated
        // Nd2Nz (GM->UB 8KiB -> TransND2NZ -> UB->L1 with per-chunk syncs).
        // Each Q row is 128 contiguous halfs (8 x 32B blocks) in GM and 16
        // contiguous halfs (1 block) per fractal in L1.
        for (uint32_t j = 0; j < 8U; ++j) {
            DataCopy(queryL1_[j * mAligned * 16U], queryGm_[queryOffset + j * 16U],
                     DataCopyParams{static_cast<uint16_t>(m), 1U, 7U, 0U});
        }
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

    // Largest N chunk (groups) whose live NZ fp32 C tile fits the 64 KiB
    // ARENA_C_OFFSET window (0..64 KiB): ceil(qRows/4) row-blocks x (N/16) x 256
    // floats <= 16384 floats. <=2 row-blocks allow 512 groups (<=64 KiB);
    // 3..4 row-blocks use 256 groups (<=64 KiB).
    __aicore__ inline uint32_t ChunkGroups(uint32_t qRows) const
    {
        return ((qRows + 3U) / 4U) <= 2U ? 512U : 256U;
    }

    __aicore__ inline void ComputeCube(const LocalTensor<int32_t>& pageTable,
                                       uint32_t groupStart, uint32_t validGroups,
                                       const LocalTensor<float>& cUb)
    {
        // --cce-auto-sync=off: drain the previous cube's V reads of cUb and
        // MTE1 reads of keyL1_ before this cube's MTE2 K staging and FIX C write
        // reuse L1/L0C/UB.
        PipeBarrier<PIPE_ALL>();
        // Assemble the single [tileN, 128] NZ operand in L1 from paged K via
        // plain GM->L1 DMA per 16-wide fractal and page segment (8 DMAs per
        // 128-row page instead of 4 rounds of software Nd2Nz UB bounce/syncs).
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
            for (uint32_t j = 0; j < 8U; ++j) {
                DataCopy(keyL1_[(j * tileN + loaded) * 16U], keyGm_[keyOffset + j * 16U],
                         DataCopyParams{static_cast<uint16_t>(chunk), 1U, 7U, 0U});
            }
            loaded += chunk;
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

        mm_.SetOrgShape(128, static_cast<int32_t>(tileN), 128);
        mm_.SetTail(qRows_ * 4U, validGroups, 128U);
        mm_.SetTensorA(queryL1_, false);
        mm_.SetTensorB(keyL1_, true);
        const uint32_t mBlocks = (qRows_ + 3U) / 4U;
        const uint32_t liveFloats = mBlocks * (tileN / 16U) * 256U;
        // Stage-6 Round 3/6: SetTensorA/B + SetOrgShape/SetTail once per chunk,
        // then drain all ceil(validGroups/baseN) N-tiles (baseN=256 from host
        // MatmulApiTiling) via Iterate()+GetTensorC() pairs. Each GetTensorC
        // waits for that tile's L0C->UB drain, so keyL1_ is never overwritten
        // while the cube still reads it (unlike un-End'ed IterateAll), and the
        // D-30 single End() in Process() is preserved. With baseN=256 each
        // chunk needs half as many drains as the previous baseN=128 tiling
        // (512 groups: 4 -> 2 tiles; 256 groups: 2 -> 1 tile). The per-tile NZ
        // layout is [nBlock=baseN/16][mBlocks][16][16] and consecutive tiles
        // stay contiguous at offset n*mBlocks*(baseN/16)*256 floats, preserving
        // the nBlock-major layout ConsumeScoreRow reads at stride mBlocks*256.
        const uint32_t nTiles = (validGroups + kCubeBaseN - 1U) / kCubeBaseN;
        const uint32_t tileFloats = mBlocks * kCubeBaseNBlocks * 256U;
        for (uint32_t n = 0; n < nTiles; ++n) {
            mm_.Iterate();
            mm_.GetTensorC<true>(cUb[n * tileFloats], 0, true);
        }
        // dav-m200 lacks a FIX->V event for L0C->UB readout: keep the full barrier.
        PipeBarrier<PIPE_ALL>();
        // Stage-6 Round 3: ReLU only the live NZ C fractals, not a fixed 64 KiB.
        Relu(cUb, cUb, liveFloats);
        PipeBarrier<PIPE_V>();
    }

private:
    // Must match the host MatmulApiTiling config in lightning_indexer_v2_tiling.cpp
    // (SetOrgShape/SetShape(128, 256, 128) + SetFixSplit(128, 256, 64)): one
    // L0C tile is [baseShape_M x 256] fp32 NZ; baseK stays 64 (E4).
    static constexpr uint32_t kCubeBaseN = 256U;
    static constexpr uint32_t kCubeBaseNBlocks = kCubeBaseN / 16U;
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
    LocalTensor<half> queryL1_;
    LocalTensor<half> keyL1_;
    LiV2Arch20Matmul mm_;
};

} // namespace LIV2Arch20
#endif // LIGHTNING_INDEXER_V2_SERVICE_CUBE_ARCH20_H
