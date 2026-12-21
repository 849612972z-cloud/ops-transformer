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
 * \file gbsa_arch20_cube.h
 * \brief Cube stages of the arch20 GBSA kernel: Q/K/V L1 staging plus the two
 *        high-level Matmul objects (QK with transposed B, PV).
 *
 * Probe-proven facts used here (stage2/probes/PROBE_REPORT.md P1/P6):
 *  - matmul::Matmul + Iterate + GetTensorC<true>(UB VECIN, NZ) is the only usable
 *    cube path on dav-m200; FP16 x FP16 -> FP32 with NZ operands and baseK = 64.
 *  - QK: S[M,512] = Q[M,256] * K[512,256]^T with "B stored [N,K] and transposed".
 *  - PV: O[M,256] = P[M,512] * V[512,256].
 *  - L0C -> UB readout is a ceil16(M)-padded 16x16 fractal image:
 *      C[m][n] = nz[(n/16)*(Mpad*16) + (m/16)*256 + (m%16)*16 + (n%16)]
 *    and the written extent is the padded extent (ceil16(M) * N elements).
 *  - The P relay must leave UB as raw NZ bytes through GM and re-enter L1 as raw
 *    NZ bytes; the UB-direct A2 variant raises AICore 507015 in this harness.
 *  - SetTail is NOT used: a partial tailN re-partitions the multi-round N
 *    iteration and corrupts valid columns, and tailK is ignored (probe-proven).
 *    Invalid columns are masked explicitly in the softmax instead.
 *  - Paged K/V gather uses GM -> L1 Nd2NzParams with dstNzC0Stride = rowCapacity
 *    (32B units), dstNzNStride = 1 for a [tokens, D] source; the destination
 *    base is the token row offset (dstRow * 16 halfs) inside the NZ buffer.
 */
#ifndef GBSA_ARCH20_CUBE_H
#define GBSA_ARCH20_CUBE_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "gbsa_arch20_common.h"
#include "gbsa_arch20_sync.h"
#include "../attn_infra/layout/gbsa_layout.hpp"
#include "../gbsa_sparse_pair_copy.hpp"
#include "../gbsa_sparse_kv_geometry.hpp"

namespace GbsaKernelArch20 {

class GbsaArch20Cube {
public:
    using QkMatmul = AscendC::Matmul<AscendC::MatmulType<AscendC::TPosition::TSCM, CubeFormat::NZ, half, false>,
                                     AscendC::MatmulType<AscendC::TPosition::TSCM, CubeFormat::NZ, half, true>,
                                     AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::NZ, float>>;
    using PvMatmul = AscendC::Matmul<AscendC::MatmulType<AscendC::TPosition::TSCM, CubeFormat::NZ, half, false>,
                                     AscendC::MatmulType<AscendC::TPosition::TSCM, CubeFormat::NZ, half, false>,
                                     AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::NZ, float>>;

    __aicore__ inline void Init(TPipe* pipe, const TCubeTiling* qkTiling, const TCubeTiling* pvTiling)
    {
        pipe_ = pipe;
        qkTiling_ = qkTiling;
        pvTiling_ = pvTiling;
        pipe_->InitBuffer(qL1Buf_, Q_ROWS_PAD * HEAD_DIM * sizeof(half));
        pipe_->InitBuffer(kL1Buf_, KV_TILE_TOKENS * HEAD_DIM * sizeof(half));
        pipe_->InitBuffer(pL1Buf_, P_TILE_ELEMS * sizeof(half));
        pipe_->InitBuffer(vL1Buf_, KV_TILE_TOKENS * HEAD_DIM * sizeof(half));
        qL1_ = qL1Buf_.Get<half>();
        kL1_ = kL1Buf_.Get<half>();
        pL1_ = pL1Buf_.Get<half>();
        vL1_ = vL1Buf_.Get<half>();
    }

    // On dav-m200 the high-level Matmul object must be registered on every core
    // before the kernel returns; cores that never run a matmul must call this too
    // (aicore timeout 507014 otherwise). Both objects stay live for the whole
    // kernel because QK and PV alternate inside every kv tile.
    __aicore__ inline void Register()
    {
        REGIST_MATMUL_OBJ(pipe_, GetSysWorkSpacePtr(), qk_, qkTiling_, pv_, pvTiling_);
    }

    __aicore__ inline void Finish()
    {
        qk_.End();
        pv_.End();
        GbsaArch20Sync::StageBarrier();
    }

    // Initialize the per-core 32 KiB GM zero scratch and clear Q L1 once per
    // kernel. K/V L1 are initialized lazily per tile (see EnsureKL1Initialized /
    // EnsureVL1Initialized): a full first tile overwrites all 512 rows, and a
    // 16-aligned partial tile never reads K columns beyond its active prefix.
    __aicore__ inline void ZeroL1(AscendC::LocalTensor<float> zeroUb, AscendC::GlobalTensor<half> scratchGm,
                                  AscendC::LocalTensor<half> scratchUb)
    {
        AscendC::Duplicate(zeroUb, 0.0F, static_cast<int32_t>(ZERO_SCRATCH_BYTES / sizeof(float)));
        GbsaArch20Sync::VToMte3();
        // Fill the per-core 32 KiB GM scratch once, then reuse it for every L1
        // region/chunk. Re-writing the identical zero scratch per chunk burned
        // ~16 redundant UB->GM copies per core at kernel start.
        AscendC::DataCopy(scratchGm, scratchUb, static_cast<int32_t>(ZERO_SCRATCH_BYTES / sizeof(half)));
        GbsaArch20Sync::Mte3ToMte2();
        ZeroRegionHalf(qL1_, Q_ROWS_PAD * HEAD_DIM * sizeof(half), scratchGm);
        GbsaArch20Sync::StageBarrier();
    }

    // K L1 rows [0, kL1HighWater_) are known to contain finite data (GatherK
    // writes a finite prefix; a full clear makes all 512 rows finite). QK only
    // needs rows < activeColumns for valid columns; a partial 16-column fractal
    // (tileTokens % 16 != 0) also reads its tail columns and must not see NaN.
    __aicore__ inline void EnsureKL1Initialized(uint32_t tileTokens, const AscendC::GlobalTensor<half>& scratchGm)
    {
        const uint32_t activeColumns = RoundUpU32(tileTokens, 16U);
        if ((tileTokens % 16U) != 0U && activeColumns > kL1HighWater_) {
            ZeroRegionHalf(kL1_, KV_TILE_TOKENS * HEAD_DIM * sizeof(half), scratchGm);
            kL1HighWater_ = KV_TILE_TOKENS;
        }
    }

    __aicore__ inline void CommitKL1Coverage(uint32_t tileTokens)
    {
        if (kL1HighWater_ < KV_TILE_TOKENS && tileTokens > kL1HighWater_) {
            kL1HighWater_ = tileTokens;
        }
    }

    // PV reads all 512 V rows; rows not overwritten by GatherV must be finite
    // so that zero P columns cannot turn stale NaN into NaN. A full 512-token
    // gather initializes every row; otherwise clear V once lazily.
    __aicore__ inline void EnsureVL1Initialized(uint32_t tileTokens, const AscendC::GlobalTensor<half>& scratchGm)
    {
        if (!vL1FullyFinite_) {
            if (tileTokens != KV_TILE_TOKENS) {
                ZeroRegionHalf(vL1_, KV_TILE_TOKENS * HEAD_DIM * sizeof(half), scratchGm);
            }
            vL1FullyFinite_ = true;
        }
    }

    // Q: groupSize rows of the packed GQA head group, ND -> L1 NZ (A operand).
    // Rows beyond groupSize stay zero (ZeroL1), so no out-of-bounds GM read is issued.
    __aicore__ inline void LoadQ(const AscendC::GlobalTensor<half>& gQ, uint64_t gmOffset, uint32_t groupSize)
    {
        AscendC::DataCopy(qL1_, gQ[gmOffset],
                          Nd2NzParams{1U, static_cast<uint16_t>(groupSize), static_cast<uint16_t>(HEAD_DIM), 0U,
                                      static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(Q_ROWS_PAD), 1U, 0U});
        GbsaArch20Sync::Mte2ToMte1();
    }

    // Union mode: pack `rows` rows of [token][head] for one 16-row chunk into Q L1.
    // Each token contributes `groupSize` contiguous head rows (token stride is
    // numHeads * D in TND); rows beyond the chunk stay zero from ZeroL1.
    __aicore__ inline void LoadUnionQ(const AscendC::GlobalTensor<half>& gQ, uint64_t gmOffset, uint32_t rows,
                                      uint32_t groupSize, uint32_t tokenStride)
    {
        const uint32_t tokens = (rows + groupSize - 1U) / groupSize;
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t rowStart = t * groupSize;
            const uint32_t rowsThis = MinU32(groupSize, rows - rowStart);
            // Rows of one token are contiguous at `embed` stride; `tokenStride`
            // advances to the next token and is applied by the gmOffset above.
            AscendC::DataCopy(qL1_[rowStart * 16U], gQ[gmOffset + static_cast<uint64_t>(t) * tokenStride],
                              AscendC::Nd2NzParams{1U, static_cast<uint16_t>(rowsThis), static_cast<uint16_t>(HEAD_DIM),
                                                   0U, static_cast<uint16_t>(HEAD_DIM),
                                                   static_cast<uint16_t>(Q_ROWS_PAD), 1U, 0U});
        }
        GbsaArch20Sync::Mte2ToMte1();
    }

    // Paged K gather for one kv tile. `firstSlot` is the global virtual sparse
    // slot of the first token of the tile; `explicitBlocks` explicit slots are
    // read from `indices`, and an optional trailing residual block is emitted
    // from `residualBlockId` (the residual slot is never stored in the tensor).
    __aicore__ inline void GatherK(const AscendC::GlobalTensor<half>& gK, const AscendC::GlobalTensor<int32_t>& gBlockTable,
                                   const AscendC::GlobalTensor<int32_t>& gIndices, uint32_t firstSlot,
                                   uint32_t explicitBlocks, uint32_t dstRow, uint32_t blockY, uint32_t tokenStride,
                                   uint64_t pageStride, uint32_t kvYBlockNum, uint32_t kvSeqlen,
                                   uint32_t pageTokensLog2, uint32_t explicitCount, uint32_t residualBlockId,
                                   uint32_t residualRows)
    {
        if (explicitBlocks != 0U) {
            GbsaSparsePairCopy::Load<true, true>(kL1_, gK, MakeKvLayoutInL1(true), gIndices, gBlockTable, firstSlot,
                                                 explicitBlocks, dstRow, HEAD_DIM, tokenStride, pageStride,
                                                 pageStride, blockY, kvYBlockNum, kvSeqlen, nullptr, 0U,
                                                 pageTokensLog2);
        }
        if (residualRows != 0U) {
            const uint32_t dstBegin = dstRow + explicitBlocks * blockY;
            EmitBlock(kL1_, gK, dstBegin, residualBlockId, gBlockTable, blockY, tokenStride, pageStride,
                      pageTokensLog2, residualRows);
        }
        GbsaArch20Sync::Mte2ToMte1();
    }

    __aicore__ inline void GatherV(const AscendC::GlobalTensor<half>& gV, const AscendC::GlobalTensor<int32_t>& gBlockTable,
                                   const AscendC::GlobalTensor<int32_t>& gIndices, uint32_t firstSlot,
                                   uint32_t explicitBlocks, uint32_t dstRow, uint32_t blockY, uint32_t tokenStride,
                                   uint64_t pageStride, uint32_t kvYBlockNum, uint32_t kvSeqlen,
                                   uint32_t pageTokensLog2, uint32_t explicitCount, uint32_t residualBlockId,
                                   uint32_t residualRows)
    {
        if (explicitBlocks != 0U) {
            GbsaSparsePairCopy::Load<false, true>(vL1_, gV, MakeKvLayoutInL1(false), gIndices, gBlockTable, firstSlot,
                                                  explicitBlocks, dstRow, HEAD_DIM, tokenStride, pageStride,
                                                  pageStride, blockY, kvYBlockNum, kvSeqlen, nullptr, 0U,
                                                  pageTokensLog2);
        }
        if (residualRows != 0U) {
            const uint32_t dstBegin = dstRow + explicitBlocks * blockY;
            EmitBlock(vL1_, gV, dstBegin, residualBlockId, gBlockTable, blockY, tokenStride, pageStride,
                      pageTokensLog2, residualRows);
        }
        GbsaArch20Sync::Mte2ToMte1();
    }

    // P relay tail: raw NZ fp16 bytes GM -> L1 (probe-proven route).
    // Only the active prefix is copied from GM; any P L1 columns that were
    // populated by a previous/larger tile but are now inactive are cleared from
    // the per-core zero scratch. Track the high-water mark of possibly non-zero
    // P L1 content so constant-active tiles pay the tail clear only once.
    __aicore__ inline void LoadPFromGm(const AscendC::GlobalTensor<half>& gP, uint64_t gmOffset, uint32_t activeElems,
                                       const AscendC::GlobalTensor<half>& zeroScratch)
    {
        AscendC::DataCopy(pL1_, gP[gmOffset], static_cast<int32_t>(activeElems));
        if (activeElems < pL1NonZeroHigh_) {
            AscendC::DataCopy(pL1_[activeElems], zeroScratch,
                              static_cast<int32_t>(pL1NonZeroHigh_ - activeElems));
        }
        pL1NonZeroHigh_ = activeElems;
        GbsaArch20Sync::Mte2ToMte1();
    }

    // QK rounds. Each round writes baseN columns of the padded NZ image into
    // sUb at the round's cumulative offset, so the round outputs concatenate into
    // one full [ceil16(M), 512] NZ buffer (n-block-major order is preserved).
    __aicore__ inline void QkRounds(AscendC::LocalTensor<float> sUb, uint32_t validCols)
    {
        const uint32_t baseN = static_cast<uint32_t>(qkTiling_->baseN);
        const uint32_t rounds = static_cast<uint32_t>(qkTiling_->singleCoreN) / baseN;
        const uint32_t neededRounds = (validCols + baseN - 1U) / baseN;
        const uint32_t loopRounds = MinU32(rounds, neededRounds);
        const uint32_t roundElems = NzNzStride(Q_ROWS_PAD) * baseN / 16U;
        qk_.SetOrgShape(static_cast<int32_t>(Q_ROWS_PAD), static_cast<int32_t>(KV_TILE_TOKENS),
                        static_cast<int32_t>(HEAD_DIM), static_cast<int32_t>(HEAD_DIM));
        qk_.SetTensorA(qL1_, false);
        qk_.SetTensorB(kL1_, true);
        for (uint32_t round = 0U; round < loopRounds; ++round) {
            qk_.Iterate();
            qk_.template GetTensorC<true>(sUb[round * roundElems], 0, true);
            GbsaArch20Sync::StageBarrier();
        }
    }

    // PV rounds (N = HEAD_DIM). P is the NZ fp16 L1 operand filled by the relay.
    __aicore__ inline void PvRounds(AscendC::LocalTensor<float> oUb)
    {
        const int32_t rounds = static_cast<int32_t>(pvTiling_->singleCoreN / pvTiling_->baseN);
        const uint32_t roundElems = NzNzStride(Q_ROWS_PAD) * static_cast<uint32_t>(pvTiling_->baseN) / 16U;
        pv_.SetOrgShape(static_cast<int32_t>(Q_ROWS_PAD), static_cast<int32_t>(HEAD_DIM),
                        static_cast<int32_t>(KV_TILE_TOKENS), static_cast<int32_t>(KV_TILE_TOKENS));
        pv_.SetTensorA(pL1_, false);
        pv_.SetTensorB(vL1_, false);
        for (int32_t round = 0; round < rounds; ++round) {
            pv_.Iterate();
            pv_.template GetTensorC<true>(oUb[static_cast<uint32_t>(round) * roundElems], 0, true);
            GbsaArch20Sync::StageBarrier();
        }
    }

private:
    // Rank-4 NZ layout whose stride vector encodes the canonical Matmul NZ image
    // (see the file header). Emit() derived strides:
    //   QK: dstNzC0Stride = stride(1)/C0 = rowCapacity, dstNzNStride = stride(2)/C0 = 1
    //   PV: dstNzC0Stride = stride(3)/C0 = rowCapacity, dstNzNStride = stride(0)/C0 = 1
    __aicore__ static inline NpuArch::layout::zN MakeKvLayoutInL1(bool isQk)
    {
        constexpr uint32_t rowCapacity = KV_TILE_TOKENS;
        constexpr uint32_t rowsByFractal = rowCapacity / 16U;
        constexpr uint32_t colsByFractal = HEAD_DIM / 16U;
        constexpr uint32_t c0 = 32U / sizeof(half); // 16
        if (isQk) {
            // element (token, d) -> (d/16)*rowCapacity*16 + token*16 + (d%16)
            return NpuArch::layout::zN(rowCapacity, HEAD_DIM, 16U, rowsByFractal, 16U, colsByFractal, c0,
                                       rowCapacity * c0, c0, NZ_FRACTAL_ELEMS);
        }
        return NpuArch::layout::zN(rowCapacity, HEAD_DIM, 16U, rowsByFractal, 16U, colsByFractal, c0,
                                   NZ_FRACTAL_ELEMS, c0, rowCapacity * c0);
    }

    __aicore__ inline void EmitBlock(const AscendC::LocalTensor<half>& dst, const AscendC::GlobalTensor<half>& src,
                                     uint32_t dstRow, uint32_t block, const AscendC::GlobalTensor<int32_t>& table,
                                     uint32_t blockY, uint32_t tokenStride, uint64_t pageStride,
                                     uint32_t pageTokensLog2, uint32_t rows)
    {
        GbsaSparsePairCopy::KvCopyGeometry geometry;
        if (!GbsaSparsePairCopy::MakeKvCopyGeometry(blockY, tokenStride, geometry, pageTokensLog2)) {
            return;
        }
        const uint32_t logicalPage = block >> geometry.pageBlockShift;
        const uint32_t physicalPage = static_cast<uint32_t>(table.GetPhyAddr()[logicalPage]);
        const uint64_t source = static_cast<uint64_t>(physicalPage) * pageStride + geometry.InnerOffset(block);
        AscendC::DataCopy(dst[dstRow * 16U], src[source],
                          Nd2NzParams{1U, static_cast<uint16_t>(rows), static_cast<uint16_t>(HEAD_DIM), 0U,
                                      static_cast<uint16_t>(tokenStride), static_cast<uint16_t>(KV_TILE_TOKENS), 1U,
                                      0U});
    }

    __aicore__ inline void ZeroRegionHalf(const AscendC::LocalTensor<half>& dst, uint32_t bytes,
                                          AscendC::GlobalTensor<half> scratchGm)
    {
        constexpr uint32_t CHUNK = ZERO_SCRATCH_BYTES;
        const uint32_t chunkElems = CHUNK / sizeof(half);
        const uint32_t totalElems = bytes / sizeof(half);
        for (uint32_t off = 0; off < totalElems; off += chunkElems) {
            const uint32_t elems = MinU32(chunkElems, totalElems - off);
            AscendC::DataCopy(dst[off], scratchGm, static_cast<int32_t>(elems));
        }
    }

    TPipe* pipe_ = nullptr;
    const TCubeTiling* qkTiling_ = nullptr;
    const TCubeTiling* pvTiling_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::A1> qL1Buf_;
    AscendC::TBuf<AscendC::TPosition::B1> kL1Buf_;
    AscendC::TBuf<AscendC::TPosition::A1> pL1Buf_;
    AscendC::TBuf<AscendC::TPosition::B1> vL1Buf_;
    AscendC::LocalTensor<half> qL1_;
    AscendC::LocalTensor<half> kL1_;
    AscendC::LocalTensor<half> pL1_;
    AscendC::LocalTensor<half> vL1_;
    QkMatmul qk_;
    PvMatmul pv_;
    uint32_t pL1NonZeroHigh_ = P_TILE_ELEMS;
    uint32_t kL1HighWater_ = 0U;
    bool vL1FullyFinite_ = false;
};

} // namespace GbsaKernelArch20

#endif // GBSA_ARCH20_CUBE_H
