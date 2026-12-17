/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_ARCH20_H
#define TEXT_GATED_RESIDUAL_ARCH20_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)

#include <cstdint>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "../text_gated_residual_tiling_data_arch20.h"
#include "text_gated_residual_cube_arch20.h"
#include "text_gated_residual_vector_arch20.h"

namespace HcArch20 {

static constexpr uint32_t HC20_CUB_FLOATS =
    HcArch20Common::HC20_M_TILE_PATH_A * HcArch20Common::HC20_BASE_N; // 64 * 128 = 8192 floats = 32 KB
static constexpr uint32_t HC20_ARENA_FLOATS = 41984U;                 // 164 KB shared UB arena (P66 padded NZ staging slots)
static constexpr uint32_t HC20_GATHER_OFF_ELEMS = 1024U;              // 4 KB (covers mTile=64 * C<=10 = 640)
static constexpr uint32_t HC20_SYNC_UB_BYTES = 512U;                  // 0.5 KB (total TPipe UB = 196.5 KB <= 224 KB)

// Software cross-core barrier over a persistent GM flag area (8 cores x 32 B).
// Each core increments its own counter monotonically; the host zeroes the pool once, so after every
// barrier all 8 counters stay equal and the area never needs a per-call host clear. The arrival
// sum is accumulated in int64 so 8*counter cannot overflow the int32 comparison at 2^28 calls.
__aicore__ inline void HcPersistentSyncAll(const AscendC::GlobalTensor<int32_t>& gmWorkspace,
                                           const AscendC::LocalTensor<int32_t>& ubWorkspace,
                                           AscendC::TPipe* pipe, uint32_t coreId)
{
    constexpr uint32_t kBlkInts = 8U;              // one 32 B block holds one core's counter slot
    constexpr uint32_t kCores = HcArch20Common::HC20_MAX_CORES;
    AscendC::PipeBarrier<PIPE_ALL>();
    const AscendC::TEventID evM2S = pipe->AllocEventID<AscendC::HardEvent::MTE2_S>();
    const AscendC::TEventID evSM3 = pipe->AllocEventID<AscendC::HardEvent::S_MTE3>();
    const AscendC::TEventID ev32 = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    const AscendC::TEventID evS2 = pipe->AllocEventID<AscendC::HardEvent::S_MTE2>();

    const uint64_t ownOff = static_cast<uint64_t>(coreId) * kBlkInts;
    AscendC::DataCopy(ubWorkspace, gmWorkspace[ownOff], static_cast<uint32_t>(kBlkInts));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evM2S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evM2S);
    const int64_t curValue = static_cast<int64_t>(ubWorkspace.GetValue(0)) + 1;
    ubWorkspace.SetValue(0, static_cast<int32_t>(curValue));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSM3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSM3);
    AscendC::DataCopy(gmWorkspace[ownOff], ubWorkspace, static_cast<uint32_t>(kBlkInts));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev32);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev32);

    const bool isFirst = (curValue == 1);
    while (true) {
        AscendC::DataCopy(ubWorkspace, gmWorkspace, static_cast<uint32_t>(kCores * kBlkInts));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evM2S);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evM2S);
        int64_t count = 0;
        if (isFirst) {
            // Mirror the legacy SoftSyncAll first-barrier handling: count own slot as 1 and re-publish it.
            ubWorkspace.SetValue(static_cast<int32_t>(coreId * kBlkInts), 1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evSM3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evSM3);
            AscendC::DataCopy(gmWorkspace[ownOff], ubWorkspace[coreId * kBlkInts],
                              static_cast<uint32_t>(kBlkInts));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev32);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev32);
            count = 1;
            for (uint32_t c = 0U; c < kCores; ++c) {
                if (c != coreId) {
                    count += static_cast<int64_t>(ubWorkspace.GetValue(static_cast<int32_t>(c * kBlkInts)));
                }
            }
        } else {
            for (uint32_t c = 0U; c < kCores; ++c) {
                count += static_cast<int64_t>(ubWorkspace.GetValue(static_cast<int32_t>(c * kBlkInts)));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evS2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evS2);
        if (count >= static_cast<int64_t>(kCores) * curValue) {
            break;
        }
    }
    pipe->ReleaseEventID<AscendC::HardEvent::MTE2_S>(evM2S);
    pipe->ReleaseEventID<AscendC::HardEvent::S_MTE3>(evSM3);
    pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(ev32);
    pipe->ReleaseEventID<AscendC::HardEvent::S_MTE2>(evS2);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Shared Arch20 implementation parameterized on the V2 nonlinearity variant:
//   HalfV2 = false: default / fallback route -- exact fp32 Div(xNorm, 1+exp(-up)) V2 path (safe for all
//                   generalization shapes, decode and small/medium batched shapes).
//   HalfV2 = true : specialized large-M/prefill route -- half-precision Counter chain with FMA-refined
//                   reciprocal + mixed vmla + double-buffered xn16 prefetch.
// The kernel entry dispatches through two independent variant classes (TextGatedResidualArch20 /
// TextGatedResidualArch20HalfV2) selected by TILING_KEY.
class TextGatedResidualArch20Base {
public:
    __aicore__ inline void InitBase(
        GM_ADDR x, GM_ADDR wDown, GM_ADDR wUp, GM_ADDR wGate, GM_ADDR gamma,
        GM_ADDR mixed, GM_ADDR inject, GM_ADDR userWs,
        const TextGatedResidualArch20TilingData* tiling, AscendC::TPipe* pipe)
    {
        tiling_ = tiling;
        pipe_ = pipe;
        coreId_ = AscendC::GetBlockIdx();

        // Shared UB buffers (total 196.5 KB <= 224 KB TPipe UB cap).
        pipe_->InitBuffer(cUbBuf_, HC20_CUB_FLOATS * sizeof(float));
        pipe_->InitBuffer(arenaBuf_, HC20_ARENA_FLOATS * sizeof(float));
        pipe_->InitBuffer(gatherOffBuf_, HC20_GATHER_OFF_ELEMS * sizeof(uint32_t));
        pipe_->InitBuffer(syncUbBuf_, HC20_SYNC_UB_BYTES);
        cUb_ = cUbBuf_.Get<float>();
        arenaF_ = arenaBuf_.Get<float>();
        gatherOffUb_ = gatherOffBuf_.Get<uint32_t>();
        syncUb_ = syncUbBuf_.Get<int32_t>();
        gateChunkStaged_ = false;

        // Hard lifecycle rule: register ONE Matmul object unconditionally on ALL cores (incl. idle).
        const TCubeTiling* mmTiling = reinterpret_cast<const TCubeTiling*>(tiling_->mmTiling);
        cube_.Init(pipe_, mmTiling, tiling_->mTile, tiling_->pathMode);

        const uint64_t m64 = static_cast<uint64_t>(tiling_->M);
        const uint64_t d64 = static_cast<uint64_t>(tiling_->D);
        const uint64_t r64 = static_cast<uint64_t>(tiling_->R);
        const uint64_t h64 = static_cast<uint64_t>(tiling_->H);
        const uint64_t c64 = static_cast<uint64_t>(tiling_->C);

        if (tiling_->pathMode == HcArch20Common::HC20_PATH_B_NSPLIT) {
            xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), m64 * d64);
            wDownGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wDown), r64 * d64);
            wUpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wUp), d64 * r64);
            mixedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mixed), m64 * h64);
            if (tiling_->useCombine != 0U) {
                wGateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wGate), c64 * d64);
                injectGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(inject), m64 * c64);
            }
            if (tiling_->hasGamma != 0U) {
                gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma), d64);
            }

            HcArch20Common::Partition16(tiling_->R, coreId_, HcArch20Common::HC20_MAX_CORES, rStart_, rCore_);
            HcArch20Common::Partition16(tiling_->H, coreId_, HcArch20Common::HC20_MAX_CORES, hStart_, hCore_);

            const uint64_t numWavesCap = static_cast<uint64_t>(HcArch20Common::PathBWaveCap(tiling_->M, tiling_->mTile));
            xnormWaveStrideElems_ = HcArch20Common::XnormSliceBytes(tiling_->mTile, tiling_->D) / sizeof(half);
            downWaveStrideElems_ = HcArch20Common::DownSliceBytes(tiling_->mTile, tiling_->R) / sizeof(half);
            gatePartSlotFloats_ = HcArch20Common::PathBGatePartSlotFloats(tiling_->mTile);
            gatePartWaveStrideFloats_ =
                static_cast<uint32_t>(HcArch20Common::PathBGatePartWaveBytes(tiling_->mTile) / sizeof(float));

            __gm__ uint8_t* wsBase = reinterpret_cast<__gm__ uint8_t*>(userWs);
            if (tiling_->barrierBufAddr != 0ULL) {
                // Host tiling already encodes the slot offset: barrierBufAddr = pool.base + slot * 512 B.
                // Do NOT add barrierSlot * 512 again here (double-offset bug: slot >= 32 escaped the 32 KB pool).
                __gm__ uint8_t* barrierPtr = reinterpret_cast<__gm__ uint8_t*>(tiling_->barrierBufAddr);
                wsBarrierGm_.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t*>(barrierPtr),
                    HcArch20Common::HC20_PATH_B_SYNC_INTS);
            } else {
                wsBarrierGm_.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t*>(wsBase + HcArch20Common::PathBBarrierOffset()),
                    HcArch20Common::HC20_PATH_B_SYNC_INTS);
            }
            wsXnormBase_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half*>(wsBase + HcArch20Common::PathBXnormOffset()),
                numWavesCap * xnormWaveStrideElems_);
            wsDownBase_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half*>(wsBase + HcArch20Common::PathBDownOffset(tiling_->M, tiling_->mTile, tiling_->D)),
                numWavesCap * downWaveStrideElems_);
            if (tiling_->useCombine != 0U) {
                wsGatePartBase_.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float*>(
                        wsBase + HcArch20Common::PathBGatePartOffset(tiling_->M, tiling_->mTile, tiling_->D, tiling_->R)),
                    numWavesCap * gatePartWaveStrideFloats_);
                {
                    const uint32_t gateRowsCap =
                        (tiling_->M < HcArch20Common::HC20_M_SUPER_MAX) ? tiling_->M : HcArch20Common::HC20_M_SUPER_MAX;
                    const uint32_t gateWaves = (gateRowsCap + tiling_->mTile - 1U) / tiling_->mTile;
                    if (coreId_ < gateWaves) {
                        const uint32_t maxWaveRows =
                            (tiling_->M < tiling_->mTile) ? tiling_->M : tiling_->mTile;
                        InitInjectGatherOffsets(gatherOffUb_, maxWaveRows, tiling_->C);
                    }
                }
            }
            return;
        }

        ComputeRowPartition();
        if (rowCount_ == 0U) {
            return;
        }

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), m64 * d64);
        wDownGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wDown), r64 * d64);
        wUpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wUp), d64 * r64);
        mixedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mixed), m64 * h64);
        if (tiling_->useCombine != 0U) {
            wGateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wGate), c64 * d64);
            injectGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(inject), m64 * c64);
        }
        if (tiling_->hasGamma != 0U) {
            gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma), d64);
        }

        // Disjoint per-core GM workspace slices (bounded by mTile, independent of M, 0 SyncAll).
        const uint64_t xnormBytes = HcArch20Common::XnormSliceBytes(tiling_->mTile, tiling_->D);
        const uint64_t downBytes = HcArch20Common::DownSliceBytes(tiling_->mTile, tiling_->R);
        const uint64_t coreWsOffset = static_cast<uint64_t>(coreId_) * (xnormBytes + downBytes);
        __gm__ uint8_t* coreWsPtr = reinterpret_cast<__gm__ uint8_t*>(userWs) + coreWsOffset;
        wsXnormCore_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(coreWsPtr),
                                     static_cast<uint64_t>(tiling_->mTile) * d64);
        wsDownCore_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(coreWsPtr + xnormBytes),
                                    static_cast<uint64_t>(tiling_->mTile) * r64);

        if (tiling_->useCombine != 0U) {
            const uint32_t maxWaveRows = (rowCount_ < tiling_->mTile) ? rowCount_ : tiling_->mTile;
            InitInjectGatherOffsets(gatherOffUb_, maxWaveRows, tiling_->C);
        }
    }

    template <bool HalfV2>
    __aicore__ inline void ProcessImpl()
    {
        if (tiling_->pathMode == HcArch20Common::HC20_PATH_B_NSPLIT) {
            ProcessPathB<HalfV2>();
        } else if (rowCount_ > 0U) {
            const uint32_t mTile = tiling_->mTile;
            for (uint32_t offset = 0U; offset < rowCount_; offset += mTile) {
                const uint32_t mWaveStart = rowStart_ + offset;
                const uint32_t mActual = (rowCount_ - offset < mTile) ? (rowCount_ - offset) : mTile;
                ProcessWave(mWaveStart, mActual);
            }
        }
        // Hard lifecycle rule: mm_.End() unconditionally on ALL cores (incl. idle).
        cube_.Finish();
    }

private:
    template <bool HalfV2>
    __aicore__ inline void ProcessPathB()
    {
        const bool decodeUbDirect =
            (tiling_->M <= HcArch20Common::HC20_PATH_B_DECODE_MAX_M) &&
            (static_cast<uint64_t>(tiling_->M) * static_cast<uint64_t>(tiling_->D) * sizeof(half) <=
             static_cast<uint64_t>(HcArch20Common::HC20_PATH_B_DECODE_UB_MAX_BYTES)) &&
            (tiling_->H <= HC20_V0_ONEPASS_MAX_H);
        if (decodeUbDirect) {
            ProcessPathBDecodeUbDirect();
        } else {
            ProcessPathBBatched<HalfV2>();
        }
    }

    // Path B Decode Fast Sub-mode: M <= 4, replicated V0 keeping xNorm in UB (0 GM xNorm writes), ONLY 1 SyncAll.
    __aicore__ inline void ProcessPathBDecodeUbDirect()
    {
        const uint32_t M = tiling_->M;
        const uint32_t D = tiling_->D;
        const uint32_t R = tiling_->R;
        const uint32_t H = tiling_->H;
        const uint32_t C = tiling_->C;
        const uint32_t kChunk = tiling_->kChunk;
        const uint32_t hTile = tiling_->hTile;
        const uint32_t mPad = 16U;
        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(C));
        const bool packedLayout = (tiling_->reserved0 == 1u);

        // Persistent UB buffer holding full row-major xNorm[M, D] (<= 64 KB) across V0, Phase 1, and Phase 2.
        AscendC::LocalTensor<half> xNormAllUb = arenaF_[0].ReinterpretCast<half>();

        // ---- Replicated V0 -> xNormAllUb (in-place, 0 GM writes, 0 barrier) ----
        {
            AscendC::LocalTensor<float> xF32Ub = arenaF_[16384];
            AscendC::LocalTensor<float> sqUb = arenaF_[18432];
            AscendC::LocalTensor<float> tmpRedUb = arenaF_[20480];
            AscendC::LocalTensor<float> sumUb = arenaF_[20736];
            AscendC::LocalTensor<float> onesSmallUb = arenaF_[20800];
            AscendC::LocalTensor<float> invSmallUb = arenaF_[20864];
            AscendC::LocalTensor<float> gammaUb = arenaF_[24576];
            const bool loadAllGammaOnce = (D <= 8192U);
            RunV0DecodeUbDirect(xGm_, gammaGm_, xNormAllUb, xF32Ub, sqUb, gammaUb,
                                tmpRedUb, sumUb, onesSmallUb, invSmallUb,
                                M, D, H, C, tiling_->eps, tiling_->hasGamma, loadAllGammaOnce);
        }

        // ---- Phase 1: Streamed L1-resident w_down (<= 512 KB) + double-buffered A1 (MTE3||MTE1) + V1 SiLU + G3 ----
        {
            AscendC::LocalTensor<half> bStageUb = arenaF_[16384].ReinterpretCast<half>();
            AscendC::LocalTensor<float> acc0Ub = arenaF_[33792];
            AscendC::LocalTensor<float> accG3Ub = arenaF_[35840];
            AscendC::LocalTensor<float> tmp1Ub = arenaF_[36096];
            AscendC::LocalTensor<float> tmp2Ub = arenaF_[38144];
            AscendC::LocalTensor<half> downOut16Ub = cUb_[0].ReinterpretCast<half>();

            const uint32_t numKChunks = (D + kChunk - 1U) / kChunk;
            const bool g3FusedOneChunk =
                (tiling_->useCombine != 0U) && (coreId_ < numKChunks) &&
                (coreId_ + HcArch20Common::HC20_MAX_CORES >= numKChunks);
            const bool g3ZeroCore = (tiling_->useCombine != 0U) && (coreId_ >= numKChunks);
            const bool g3MultiChunk =
                (tiling_->useCombine != 0U) && (coreId_ + HcArch20Common::HC20_MAX_CORES < numKChunks);

            // Pre-zero BOTH a1 slots once (64 KB) so padded rows [M, 16) stay 0 across all K-chunks.
            cube_.ZeroA1(bStageUb, 2U * mPad * kChunk);

            // P66/P34: weight staging. weight_layout=1 uses the single packed GM->L1 load; standard ND streams
            // 512B-aligned bulk GM->UB tiles + in-UB NZ reorder + large-block UB->L1 stores. The fused gate
            // chunk (dedicated 32 KB L1 gate slot) is staged once here (blocking, small) before the pipelined
            // w_down streaming.
            if (g3FusedOneChunk) {
                const uint32_t g3K0 = coreId_ * kChunk;
                const uint32_t g3KActual = (D - g3K0 < kChunk) ? (D - g3K0) : kChunk;
                cube_.StreamGateChunkNd(wGateGm_, bStageUb, 0U, C, g3K0, g3KActual, D,
                                        HC20_PATH_B_L1_GATE_OFF, true);
            }
            if (packedLayout) {
                // weight_layout=1: the caller's prepacked down block for this core is already in NZ layout.
                cube_.LoadPackedB(wDownGm_, static_cast<uint64_t>(rStart_) * D,
                                  static_cast<uint32_t>(rCore_) * D);
            }

            const AscendC::TEventID evM31[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE1>(),
                                                pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE1>()};
            const AscendC::TEventID evM13[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE3>(),
                                                pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE3>()};

            // A3 (搬运与计算重叠), standard ND path: stream one w_down K-chunk per iteration asynchronously
            // (512B-aligned bulk GM->UB + in-UB NZ reorder + contiguous UB->L1) and overlap chunk kc+1 staging
            // (MTE2/V/MTE3) with chunk kc Cube G1 + V accumulation. L1 B regions are disjoint per K-chunk;
            // evBReady/evBRel (MTE3->MTE1 ready + MTE1->MTE3 release) order each chunk's store before its
            // Cube read and pair the double-buffered ready event exactly like the A1 slot protocol.
            const bool pipeNd = !packedLayout;
            HcCubeEngine::HcNdStreamCtx ndCtx;
            AscendC::TEventID evBReady[2] = {static_cast<AscendC::TEventID>(0), static_cast<AscendC::TEventID>(0)};
            AscendC::TEventID evBRel[2] = {static_cast<AscendC::TEventID>(0), static_cast<AscendC::TEventID>(0)};
            if (pipeNd) {
                evBReady[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
                evBReady[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
                evBRel[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
                evBRel[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
            }

            const uint32_t k0InitLen = (D < kChunk) ? D : kChunk;
            cube_.StageDecodeXnormChunkToA1SlotAsync(0U, xNormAllUb, M, 0U, k0InitLen, D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(evM31[0]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(evM13[1]);
            if (pipeNd) {
                cube_.BeginNdStream(ndCtx);
                cube_.StageWeightDownChunkNd(wDownGm_, bStageUb, rStart_, rCore_, D, 0U, k0InitLen, ndCtx);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(evBReady[0]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[1]);
            }

            for (uint32_t kc = 0U; kc < numKChunks; ++kc) {
                const uint32_t k0 = kc * kChunk;
                const uint32_t kActual = (D - k0 < kChunk) ? (D - k0) : kChunk;
                const uint32_t slot = kc & 1U;
                const uint32_t nextSlot = slot ^ 1U;

                if (kc + 1U < numKChunks) {
                    const uint32_t nextK0 = (kc + 1U) * kChunk;
                    const uint32_t nextKActual = (D - nextK0 < kChunk) ? (D - nextK0) : kChunk;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evM13[nextSlot]);
                    cube_.StageDecodeXnormChunkToA1SlotAsync(nextSlot, xNormAllUb, M, nextK0, nextKActual, D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(evM31[nextSlot]);
                    if (pipeNd) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[nextSlot]);
                        cube_.StageWeightDownChunkNd(wDownGm_, bStageUb, rStart_, rCore_, D, nextK0,
                                                     nextKActual, ndCtx);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(evBReady[nextSlot]);
                    }
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(evM31[slot]);
                if (pipeNd) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(evBReady[slot]);
                }
                cube_.ComputeTileToUbNoBarrier(cUb_, slot, k0 * rCore_, M, rCore_, kActual);
                const uint32_t g1Elems = mPad * rCore_;
                if (kc == 0U) {
                    VecCopyF32(acc0Ub, cUb_, g1Elems);
                } else {
                    VecAddF32(acc0Ub, acc0Ub, cUb_, g1Elems);
                }

                if (g3FusedOneChunk && kc == coreId_) {
                    cube_.ComputeTileToUbNoBarrier(cUb_, slot, HC20_PATH_B_L1_GATE_OFF, M, C, kActual);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(evM13[slot]);
                    VecCopyF32(accG3Ub, cUb_, mPad * 16U);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(evM13[slot]);
                }
                if (pipeNd) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[slot]);
                }
            }

            if (pipeNd) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[0]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[1]);
                cube_.EndNdStream(ndCtx);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(evBReady[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(evBReady[1]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(evBRel[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(evBRel[1]);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evM13[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evM13[1]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(evM31[0]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(evM31[1]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(evM13[0]);
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(evM13[1]);
            AscendC::PipeBarrier<PIPE_ALL>();

            if (g3MultiChunk) {
                bool g3HasAcc = false;
                for (uint32_t kc = coreId_; kc < numKChunks; kc += HcArch20Common::HC20_MAX_CORES) {
                    const uint32_t k0 = kc * kChunk;
                    const uint32_t kActual = (D - k0 < kChunk) ? (D - k0) : kChunk;
                    cube_.StageDecodeXnormChunkToA1SlotAsync(0U, xNormAllUb, M, k0, kActual, D);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    cube_.StreamGateChunkNd(wGateGm_, bStageUb, 0U, C, k0, kActual, D, 0U, true);
                    cube_.ComputeTileToUb(cUb_, M, C, kActual);
                    if (!g3HasAcc) {
                        VecCopyF32(accG3Ub, cUb_, mPad * 16U);
                        g3HasAcc = true;
                    } else {
                        VecAddF32(accG3Ub, accG3Ub, cUb_, mPad * 16U);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }

            RunV1Silu(downOut16Ub, acc0Ub, tmp1Ub, tmp2Ub, M, mPad, rCore_, invC);
            AscendC::DataCopy(wsDownBase_[static_cast<uint64_t>(rStart_) * mPad], downOut16Ub, mPad * rCore_);
            if (tiling_->useCombine != 0U) {
                if (g3ZeroCore) {
                    VecZeroF32(accG3Ub, mPad * 16U);
                } else {
                    ZeroPaddedRowsF32Nz(accG3Ub, M, mPad, 16U);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(wsGatePartBase_[static_cast<uint64_t>(coreId_) * gatePartSlotFloats_],
                                  accG3Ub, mPad * 16U);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // ---- Single Barrier (unconditional across all 8 cores) ----
        HcPersistentSyncAll(wsBarrierGm_, syncUb_, pipe_, coreId_);
        AscendC::PipeBarrier<PIPE_ALL>();

        // ---- Phase 2: L1-resident w_up (<= 512 KB) + Load wsDownBase_ ONCE -> G2 + V2 -> mixedGm_ ----
        {
            AscendC::LocalTensor<half> bStageUb = arenaF_[16384].ReinterpretCast<half>();
            AscendC::LocalTensor<float> mixAccUb = arenaF_[33792];
            AscendC::LocalTensor<float> upRowUb = arenaF_[34304];
            AscendC::LocalTensor<float> xnF32Ub = arenaF_[34816];
            AscendC::LocalTensor<float> tmpUb = arenaF_[35328];
            AscendC::LocalTensor<half> out16Ub = arenaF_[35840].ReinterpretCast<half>();

            // A3 (搬运与计算重叠) for standard ND: per (h0Sub, ch) slices are staged asynchronously (P66
            // 512B-aligned bulk GM->UB + in-UB NZ reorder + large-block UB->L1) and slice i+1's staging
            // overlaps slice i's Cube G2 + V2 (disjoint L1 B regions, MTE3_MTE1 ready event per slice).
            const bool pipeNd = !packedLayout;
            HcCubeEngine::HcNdStreamCtx ndCtx;
            AscendC::TEventID evA21 = static_cast<AscendC::TEventID>(0);
            AscendC::TEventID evBReady[2] = {static_cast<AscendC::TEventID>(0), static_cast<AscendC::TEventID>(0)};
            AscendC::TEventID evBRel[2] = {static_cast<AscendC::TEventID>(0), static_cast<AscendC::TEventID>(0)};
            const uint32_t numHSlices = (hCore_ + hTile - 1U) / hTile;
            const uint32_t totalSlices = numHSlices * C;
            if (pipeNd) {
                evA21 = pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
                evBReady[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
                evBReady[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
                evBRel[0] = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
                evBRel[1] = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
                // Async GM->L1 A1 load (wsDownBase_), ordered before the first G2 via MTE2_MTE1.
                cube_.LoadNzToA1SlotAsync(0U, wsDownBase_, 0U, mPad, R);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evA21);
                cube_.BeginNdStream(ndCtx);
                cube_.StageWeightUpSliceNd(wUpGm_, bStageUb, hStart_, hCore_, hTile, H, R, 0U, 0U, ndCtx);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(evBReady[0]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[1]);
            } else {
                // weight_layout=1: the caller's prepacked up block for this core is already in NZ layout.
                cube_.LoadPackedB(wUpGm_, static_cast<uint64_t>(hStart_) * C * R,
                                  static_cast<uint32_t>(C) * hCore_ * R);
                cube_.LoadNzToA1(wsDownBase_, 0U, mPad, R);
            }

            uint32_t sliceIdx = 0U;
            for (uint32_t h0Sub = 0U; h0Sub < hCore_; h0Sub += hTile) {
                const uint32_t hActual = (hCore_ - h0Sub < hTile) ? (hCore_ - h0Sub) : hTile;
                for (uint32_t ch = 0U; ch < C; ++ch, ++sliceIdx) {
                    if (pipeNd) {
                        const uint32_t nextIdx = sliceIdx + 1U;
                        if (nextIdx < totalSlices) {
                            const uint32_t nextHSlice = nextIdx / C;
                            const uint32_t nextCh = nextIdx % C;
                            const uint32_t nextH0 = nextHSlice * hTile;
                            const uint32_t slot = sliceIdx & 1U;
                            const uint32_t nextSlot = slot ^ 1U;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[nextSlot]);
                            cube_.StageWeightUpSliceNd(wUpGm_, bStageUb, hStart_, hCore_, hTile, H, R,
                                                      nextH0, nextCh, ndCtx);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(evBReady[nextSlot]);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(evBReady[sliceIdx & 1U]);
                        if (sliceIdx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA21);
                        }
                    }
                    const uint32_t d0 = ch * H + hStart_ + h0Sub;
                    const uint32_t b1Off = (ch * hCore_ + h0Sub) * R;
                    cube_.ComputeTileToUbNoBarrier(cUb_, 0U, b1Off, M, hActual, R);
                    if (pipeNd) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[sliceIdx & 1U]);
                    }
                    RunV2DecodeUbDirectChannel(mixAccUb, cUb_, upRowUb, xNormAllUb, xnF32Ub, tmpUb,
                                               d0, M, hActual, D, (ch == 0U));
                }
                RunV2DecodeUbDirectStoreMixed(mixedGm_, mixAccUb, out16Ub, M, hStart_ + h0Sub, hActual, H, invC);
            }

            if (pipeNd) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[0]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(evBRel[1]);
                cube_.EndNdStream(ndCtx);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evA21);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(evBReady[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(evBReady[1]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(evBRel[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(evBRel[1]);
            }
        }

        // Core 0 ONLY: deterministic 0..7 reduction of ws_gate_part -> injectGm_
        if (tiling_->useCombine != 0U && coreId_ == 0U) {
            ReduceGatePartAndRunV1Inject(0U, 0U, M, mPad, C, invC);
        }
    }

    // Path B Batched / Prefill Sub-mode: super-waves of up to 1024 rows, collaborative V0, L1-resident B across waves,
    // double-buffered A1 GM->L1 prefetch in Phase 1, and MTE2+Cube+V2+MTE3 overlap in Phase 2.
    template <bool HalfV2>
    __aicore__ inline void ProcessPathBBatched()
    {
        const uint32_t M = tiling_->M;
        const uint32_t D = tiling_->D;
        const uint32_t R = tiling_->R;
        const uint32_t H = tiling_->H;
        const uint32_t C = tiling_->C;
        const uint32_t mTile = tiling_->mTile;
        const uint32_t hTile = tiling_->hTile;
        const uint32_t kChunk = tiling_->kChunk;
        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(C));
        const uint32_t numKChunks = (D + kChunk - 1U) / kChunk;
        const bool packedLayout = (tiling_->reserved0 == 1u);

        const bool g3FusedOneChunk =
            (tiling_->useCombine != 0U) && (coreId_ < numKChunks) &&
            (coreId_ + HcArch20Common::HC20_MAX_CORES >= numKChunks);
        const bool g3ZeroCore = (tiling_->useCombine != 0U) && (coreId_ >= numKChunks);
        const bool g3MultiChunk =
            (tiling_->useCombine != 0U) && (coreId_ + HcArch20Common::HC20_MAX_CORES < numKChunks);

        for (uint32_t mSuperStart = 0U; mSuperStart < M; mSuperStart += HcArch20Common::HC20_M_SUPER_MAX) {
            const uint32_t mSuperActual =
                (M - mSuperStart < HcArch20Common::HC20_M_SUPER_MAX)
                    ? (M - mSuperStart) : HcArch20Common::HC20_M_SUPER_MAX;
            const uint32_t numWaves = (mSuperActual + mTile - 1U) / mTile;

            // ---- Collaborative V0 across all 8 cores -> wsXnormBase_ ----
            RunV0Collaborative(pipe_, xGm_, gammaGm_, wsXnormBase_, arenaF_,
                               coreId_, mSuperStart, mSuperActual, mTile, xnormWaveStrideElems_,
                               D, H, C, tiling_->eps, tiling_->hasGamma);

            // ---- Barrier #1 (unconditional across all 8 cores) ----
            AscendC::PipeBarrier<PIPE_ALL>();
            HcPersistentSyncAll(wsBarrierGm_, syncUb_, pipe_, coreId_);
            AscendC::PipeBarrier<PIPE_ALL>();

            // ---- Phase 1: L1-resident w_down (<= 512 KB loaded ONCE) + double-buffered A1 prefetch + V1 SiLU + G3 ----
            {
                AscendC::LocalTensor<half> bStageUb = arenaF_[0].ReinterpretCast<half>();
                AscendC::LocalTensor<float> acc0Ub = arenaF_[17408];
                AscendC::LocalTensor<float> accG3Ub = arenaF_[25600];
                AscendC::LocalTensor<float> tmp1Ub = arenaF_[0];
                AscendC::LocalTensor<float> tmp2Ub = arenaF_[8192];
                const AscendC::LocalTensor<half> downOutSlots[2] = {
                    arenaF_[26624].ReinterpretCast<half>(), arenaF_[30720].ReinterpretCast<half>()};

                // Stage core's ENTIRE w_down slice [rStart..+rCore, 0..D] into L1 b1Local_ ONCE (cross-tile ping-pong).
                if (packedLayout) {
                    cube_.LoadPackedB(wDownGm_, static_cast<uint64_t>(rStart_) * D,
                                      static_cast<uint32_t>(rCore_) * D);
                } else {
                    // P66/P34: 512B-aligned bulk GM->UB load + in-UB NZ reorder + large contiguous UB->L1 store.
                    cube_.StreamWeightDownNd(wDownGm_, bStageUb, rStart_, rCore_, D, kChunk);
                }

                // If core owns exactly 1 G3 K-chunk (all D <= 8192 incl. Qwen4), stage w_gate chunk ONCE in L1 gate slot
                // so G3 shares a1Local_ with G1 (zero second read of wsXnorm!). P34: the dedicated 32 KB L1 gate
                // slot is never touched by w_down/w_up staging, so it is kept across super-waves and staged only once.
                if (g3FusedOneChunk) {
                    if (!gateChunkStaged_) {
                        const uint32_t g3K0 = coreId_ * kChunk;
                        const uint32_t g3KActual = (D - g3K0 < kChunk) ? (D - g3K0) : kChunk;
                        cube_.StreamGateChunkNd(wGateGm_, bStageUb, 0U, C, g3K0, g3KActual, D,
                                                HC20_PATH_B_L1_GATE_OFF, true);
                        gateChunkStaged_ = true;
                    }
                } else if (g3ZeroCore) {
                    VecZeroF32(accG3Ub, mTile * 16U);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                const AscendC::TEventID evM21[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>(),
                                           pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>()};
                const AscendC::TEventID evM12[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>(),
                                           pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>()};
                const AscendC::TEventID evDownM3V[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>(),
                                               pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>()};
                const AscendC::TEventID evDownVM3[2] = {pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>(),
                                               pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>()};
                const AscendC::TEventID evG3M3V = pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>();
                const AscendC::TEventID evG3VM3 = pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>();

                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evDownM3V[0]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evDownM3V[1]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evG3M3V);

                for (uint32_t w = 0U; w < numWaves; ++w) {
                    const uint32_t mWaveActual =
                        (mSuperActual - w * mTile < mTile) ? (mSuperActual - w * mTile) : mTile;
                    const uint32_t mPad = HcArch20Common::AlignUpU32(mWaveActual, 16U);
                    const AscendC::GlobalTensor<half> wsXnormWave =
                        wsXnormBase_[static_cast<uint64_t>(w) * xnormWaveStrideElems_];
                    const AscendC::GlobalTensor<half> wsDownWave =
                        wsDownBase_[static_cast<uint64_t>(w) * downWaveStrideElems_];

                    // Double-buffered GM->L1 prefetch across K-chunks: MTE2 overlaps Cube G1 + VEC accumulate!
                    const uint32_t k0InitLen = (D < kChunk) ? D : kChunk;
                    cube_.LoadNzToA1SlotAsync(0U, wsXnormWave, 0U, mPad, k0InitLen);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evM21[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evM12[1]);

                    for (uint32_t kc = 0U; kc < numKChunks; ++kc) {
                        const uint32_t k0 = kc * kChunk;
                        const uint32_t kActual = (D - k0 < kChunk) ? (D - k0) : kChunk;
                        const uint32_t slot = kc & 1U;
                        const uint32_t nextSlot = slot ^ 1U;

                        if (kc + 1U < numKChunks) {
                            const uint32_t nextK0 = (kc + 1U) * kChunk;
                            const uint32_t nextKActual = (D - nextK0 < kChunk) ? (D - nextK0) : kChunk;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evM12[nextSlot]);
                            cube_.LoadNzToA1SlotAsync(nextSlot, wsXnormWave, nextK0, mPad, nextKActual);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evM21[nextSlot]);
                        }

                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evM21[slot]);
                        cube_.ComputeTileToUbNoBarrier(cUb_, slot, k0 * rCore_, mWaveActual, rCore_, kActual);

                        const uint32_t g1Elems = mPad * rCore_;
                        if (kc == 0U) {
                            VecCopyF32(acc0Ub, cUb_, g1Elems);
                        } else {
                            VecAddF32(acc0Ub, acc0Ub, cUb_, g1Elems);
                        }

                        if (g3FusedOneChunk && kc == coreId_) {
                            cube_.ComputeTileToUbNoBarrier(cUb_, slot, HC20_PATH_B_L1_GATE_OFF, mWaveActual, C, kActual);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evM12[slot]);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evG3M3V);
                            VecCopyF32(accG3Ub, cUb_, mPad * 16U);
                            ZeroPaddedRowsF32Nz(accG3Ub, mWaveActual, mPad, 16U);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evG3VM3);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evG3VM3);
                            const uint64_t partOff =
                                static_cast<uint64_t>(w) * gatePartWaveStrideFloats_ +
                                static_cast<uint64_t>(coreId_) * gatePartSlotFloats_;
                            AscendC::DataCopy(wsGatePartBase_[partOff], accG3Ub, mPad * 16U);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evG3M3V);
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evM12[slot]);
                        }
                    }

                    // Strictly consume both A1 MTE1_MTE2 tokens at end of wave's K-loop (proven 1:1 for all numKChunks>=1).
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evM12[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evM12[1]);

                    // V1 SiLU -> double-buffered downOutSlots[w & 1] -> async MTE3 store to wsDownWave!
                    // Emit -SiLU(z) with z' = -down_raw*invC: fl(a*(-c)) == -fl(a*c) bit-exactly, so
                    // z'/(1+exp(z')) == -SiLU(z). G2 then feeds -up straight into V2's Exp(-up) (no Muls(-1) pass).
                    const uint32_t dSlot = w & 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evDownM3V[dSlot]);
                    ZeroPaddedRowsF32Nz(acc0Ub, mWaveActual, mPad, rCore_);
                    const uint32_t siluTotal = mPad * rCore_;
                    AscendC::Muls(tmp1Ub, acc0Ub, -invC, siluTotal);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tmp2Ub, tmp1Ub, siluTotal);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(tmp2Ub, tmp2Ub, 1.0f, siluTotal);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Div(tmp1Ub, tmp1Ub, tmp2Ub, siluTotal);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(downOutSlots[dSlot], tmp1Ub, AscendC::RoundMode::CAST_NONE, siluTotal);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evDownVM3[dSlot]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evDownVM3[dSlot]);
                    AscendC::DataCopy(wsDownWave[static_cast<uint64_t>(rStart_) * mPad], downOutSlots[dSlot], siluTotal);
                    if (g3ZeroCore) {
                        const uint64_t partOff =
                            static_cast<uint64_t>(w) * gatePartWaveStrideFloats_ +
                            static_cast<uint64_t>(coreId_) * gatePartSlotFloats_;
                        AscendC::DataCopy(wsGatePartBase_[partOff], accG3Ub, mPad * 16U);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evDownM3V[dSlot]);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evDownM3V[0]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evDownM3V[1]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evG3M3V);
                AscendC::PipeBarrier<PIPE_ALL>();

                pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evM21[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evM21[1]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(evM12[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(evM12[1]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evDownM3V[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evDownM3V[1]);
                pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evDownVM3[0]);
                pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evDownVM3[1]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evG3M3V);
                pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evG3VM3);

                // Multi-chunk G3 fallback for D > 8192 (reuses b1Local_[0] after all G1 waves complete).
                if (g3MultiChunk) {
                    uint32_t chunkIdx = 0U;
                    for (uint32_t kc = coreId_; kc < numKChunks; kc += HcArch20Common::HC20_MAX_CORES, ++chunkIdx) {
                        const uint32_t k0 = kc * kChunk;
                        const uint32_t kActual = (D - k0 < kChunk) ? (D - k0) : kChunk;
                        cube_.StreamGateChunkNd(wGateGm_, bStageUb, 0U, C, k0, kActual, D,
                                                chunkIdx * 16U * kChunk, true);
                    }
                    for (uint32_t w = 0U; w < numWaves; ++w) {
                        const uint32_t mWaveActual =
                            (mSuperActual - w * mTile < mTile) ? (mSuperActual - w * mTile) : mTile;
                        const uint32_t mPad = HcArch20Common::AlignUpU32(mWaveActual, 16U);
                        const AscendC::GlobalTensor<half> wsXnormWave =
                            wsXnormBase_[static_cast<uint64_t>(w) * xnormWaveStrideElems_];
                        chunkIdx = 0U;
                        for (uint32_t kc = coreId_; kc < numKChunks; kc += HcArch20Common::HC20_MAX_CORES, ++chunkIdx) {
                            const uint32_t k0 = kc * kChunk;
                            const uint32_t kActual = (D - k0 < kChunk) ? (D - k0) : kChunk;
                            cube_.LoadNzToA1(wsXnormWave, k0, mPad, kActual);
                            cube_.ComputeTileToUbFromB1Off(cUb_, chunkIdx * 16U * kChunk, mWaveActual, C, kActual);
                            if (chunkIdx == 0U) {
                                VecCopyF32(accG3Ub, cUb_, mPad * 16U);
                            } else {
                                VecAddF32(accG3Ub, accG3Ub, cUb_, mPad * 16U);
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                        ZeroPaddedRowsF32Nz(accG3Ub, mWaveActual, mPad, 16U);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint64_t partOff =
                            static_cast<uint64_t>(w) * gatePartWaveStrideFloats_ +
                            static_cast<uint64_t>(coreId_) * gatePartSlotFloats_;
                        AscendC::DataCopy(wsGatePartBase_[partOff], accG3Ub, mPad * 16U);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }

            // ---- Barrier #2 (unconditional across all 8 cores) ----
            AscendC::PipeBarrier<PIPE_ALL>();
            HcPersistentSyncAll(wsBarrierGm_, syncUb_, pipe_, coreId_);
            AscendC::PipeBarrier<PIPE_ALL>();

            // ---- Phase 2: L1-resident w_up (<= 512 KB loaded ONCE) + overlapped MTE2/Cube/V2/MTE3 -> mixedGm_ ----
            {
                AscendC::LocalTensor<half> bStageUb = arenaF_[0].ReinterpretCast<half>();

                // Stage core's ENTIRE w_up slice [ch*H + hStart..+hCore, 0..R] into L1 b1Local_ ONCE (cross-tile ping-pong).
                if (packedLayout) {
                    cube_.LoadPackedB(wUpGm_, static_cast<uint64_t>(hStart_) * C * R,
                                      static_cast<uint32_t>(C) * hCore_ * R);
                } else {
                    // P66/P34: 512B-aligned bulk GM->UB load + in-UB NZ reorder + large-block UB->L1 store.
                    cube_.StreamWeightUpNd(wUpGm_, bStageUb, hStart_, hCore_, hTile, C, H, R);
                }

                if constexpr (HalfV2) {
                    // 160 KB arenaF_: double-buffered xn16 (2x16KB) + half V2 buffers + mixAcc + store buffers.
                    // upHalf doubles as the refinement scratch after Exp, freeing the tmp slot for xn16 prefetch.
                    const AscendC::LocalTensor<half> xn16Slots[2] = {
                        arenaF_[0].ReinterpretCast<half>(), arenaF_[4096].ReinterpretCast<half>()};
                    AscendC::LocalTensor<half> upHalfUb = arenaF_[8192].ReinterpretCast<half>();
                    AscendC::LocalTensor<half> expHalfUb = arenaF_[12288].ReinterpretCast<half>();
                    AscendC::LocalTensor<half> sigHalfUb = arenaF_[16384].ReinterpretCast<half>();
                    AscendC::LocalTensor<float> mixAccUb = arenaF_[20480];
                    AscendC::LocalTensor<half> outNzUb = arenaF_[28672].ReinterpretCast<half>();
                    const AscendC::LocalTensor<half> outRowSlots[2] = {
                        arenaF_[32768].ReinterpretCast<half>(), arenaF_[36864].ReinterpretCast<half>()};

                    const AscendC::TEventID evM2V[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>(),
                                              pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>()};
                    const AscendC::TEventID evVM2[2] = {pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>(),
                                              pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>()};
                    const AscendC::TEventID evA1M21 = pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
                    const AscendC::TEventID evA1M12 = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
                    const AscendC::TEventID evM3V[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>(),
                                               pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>()};
                    const AscendC::TEventID evVM3[2] = {pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>(),
                                               pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>()};

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVM2[0]);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVM2[1]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[1]);

                    uint32_t outSlot = 0U;
                    uint32_t inSlot = 0U;
                    for (uint32_t w = 0U; w < numWaves; ++w) {
                        const uint32_t mWaveStart = mSuperStart + w * mTile;
                        const uint32_t mWaveActual =
                            (mSuperActual - w * mTile < mTile) ? (mSuperActual - w * mTile) : mTile;
                        const uint32_t mPad = HcArch20Common::AlignUpU32(mWaveActual, 16U);
                        const AscendC::GlobalTensor<half> wsXnormWave =
                            wsXnormBase_[static_cast<uint64_t>(w) * xnormWaveStrideElems_];
                        const AscendC::GlobalTensor<half> wsDownWave =
                            wsDownBase_[static_cast<uint64_t>(w) * downWaveStrideElems_];

                        // Load full wsDownWave [R/16, mPad, 16] into a1Slot 0 ONCE per wave (no PIPE_ALL so MTE3 overlaps!).
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                        cube_.LoadNzToA1SlotAsync(0U, wsDownWave, 0U, mPad, R);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evA1M21);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA1M21);

                        for (uint32_t h0Sub = 0U; h0Sub < hCore_; h0Sub += hTile) {
                            const uint32_t hActual = (hCore_ - h0Sub < hTile) ? (hCore_ - h0Sub) : hTile;
                            // outNzUb is free during the channel loop: fill it with 1.0h once for the FMA refinement.
                            AscendC::Duplicate(outNzUb, static_cast<half>(1.0f), mPad * hActual);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t ch = 0U; ch < C; ++ch) {
                                const uint32_t d0 = ch * H + hStart_ + h0Sub;
                                const uint32_t b1Off = (ch * hCore_ + h0Sub) * R;
                                // Issue MTE2 prefetch of wsXnormWave BEFORE Cube G2 so MTE2 runs in parallel with MTE1+MAC!
                                // Double-buffered xn16 slot lets the next channel's MTE2 overlap this tile's V2 tail.
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[inSlot]);
                                AscendC::DataCopy(xn16Slots[inSlot], wsXnormWave[static_cast<uint64_t>(d0) * mPad],
                                                  mPad * hActual);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V[inSlot]);

                                cube_.ComputeTileToUbNoBarrier(cUb_, 0U, b1Off, mWaveActual, hActual, R);

                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2V[inSlot]);
                                RunV2SigmoidMixChannelDirectHalf(mixAccUb, cUb_, xn16Slots[inSlot], upHalfUb, expHalfUb,
                                                             sigHalfUb, outNzUb, mWaveActual, mPad, hActual,
                                                             (ch == 0U), evVM2[inSlot]);
                                inSlot ^= 1U;
                            }
                            RunV2StoreMixedPipelined(mixedGm_, mixAccUb, outNzUb, outRowSlots[outSlot],
                                                     mWaveStart, mWaveActual, mPad, hStart_ + h0Sub, hActual, H, invC,
                                                     evM3V[outSlot], evVM3[outSlot]);
                            outSlot ^= 1U;
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    }

                    // Drain all strictly paired events before Core 0 G3 reduce / next super-wave.
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[1]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[1]);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V[0]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V[1]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVM2[0]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVM2[1]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evA1M21);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[0]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[1]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3[0]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3[1]);
                } else {
                    // Full 160 KB arenaF_ is now dedicated to single-pass 8192-float V2 + double-buffered outRow MTE3 store:
                    // xn16(16KB) + xnF32(32KB) + tmp(32KB) + mixAcc(32KB) + outNz(16KB) + outRow[2x16KB] = 160 KB exact!
                    AscendC::LocalTensor<half> xn16Ub = arenaF_[0].ReinterpretCast<half>();
                    AscendC::LocalTensor<float> xnF32Ub = arenaF_[4096];
                    AscendC::LocalTensor<float> tmpUb = arenaF_[12288];
                    AscendC::LocalTensor<float> mixAccUb = arenaF_[20480];
                    AscendC::LocalTensor<half> outNzUb = arenaF_[28672].ReinterpretCast<half>();
                    const AscendC::LocalTensor<half> outRowSlots[2] = {
                        arenaF_[32768].ReinterpretCast<half>(), arenaF_[36864].ReinterpretCast<half>()};

                    const AscendC::TEventID evM2V = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
                    const AscendC::TEventID evVM2 = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
                    const AscendC::TEventID evA1M21 = pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
                    const AscendC::TEventID evA1M12 = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
                    const AscendC::TEventID evM3V[2] = {pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>(),
                                               pipe_->AllocEventID<AscendC::HardEvent::MTE3_V>()};
                    const AscendC::TEventID evVM3[2] = {pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>(),
                                               pipe_->AllocEventID<AscendC::HardEvent::V_MTE3>()};

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVM2);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[1]);

                    uint32_t outSlot = 0U;
                    for (uint32_t w = 0U; w < numWaves; ++w) {
                        const uint32_t mWaveStart = mSuperStart + w * mTile;
                        const uint32_t mWaveActual =
                            (mSuperActual - w * mTile < mTile) ? (mSuperActual - w * mTile) : mTile;
                        const uint32_t mPad = HcArch20Common::AlignUpU32(mWaveActual, 16U);
                        const AscendC::GlobalTensor<half> wsXnormWave =
                            wsXnormBase_[static_cast<uint64_t>(w) * xnormWaveStrideElems_];
                        const AscendC::GlobalTensor<half> wsDownWave =
                            wsDownBase_[static_cast<uint64_t>(w) * downWaveStrideElems_];

                        // Load full wsDownWave [R/16, mPad, 16] into a1Slot 0 ONCE per wave (no PIPE_ALL so MTE3 overlaps!).
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                        cube_.LoadNzToA1SlotAsync(0U, wsDownWave, 0U, mPad, R);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evA1M21);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA1M21);

                        for (uint32_t h0Sub = 0U; h0Sub < hCore_; h0Sub += hTile) {
                            const uint32_t hActual = (hCore_ - h0Sub < hTile) ? (hCore_ - h0Sub) : hTile;
                            for (uint32_t ch = 0U; ch < C; ++ch) {
                                const uint32_t d0 = ch * H + hStart_ + h0Sub;
                                const uint32_t b1Off = (ch * hCore_ + h0Sub) * R;
                                // Issue MTE2 prefetch of wsXnormWave BEFORE Cube G2 so MTE2 runs in parallel with MTE1+MAC!
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2);
                                AscendC::DataCopy(xn16Ub, wsXnormWave[static_cast<uint64_t>(d0) * mPad], mPad * hActual);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V);

                                cube_.ComputeTileToUbNoBarrier(cUb_, 0U, b1Off, mWaveActual, hActual, R);

                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2V);
                                RunV2SigmoidMixChannelDirectF32(mixAccUb, cUb_, xn16Ub, xnF32Ub, tmpUb,
                                                             mWaveActual, mPad, hActual, (ch == 0U), evVM2);
                            }
                            RunV2StoreMixedPipelined(mixedGm_, mixAccUb, outNzUb, outRowSlots[outSlot],
                                                     mWaveStart, mWaveActual, mPad, hStart_ + h0Sub, hActual, H, invC,
                                                     evM3V[outSlot], evVM3[outSlot]);
                            outSlot ^= 1U;
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    }

                    // Drain all strictly paired events before Core 0 G3 reduce / next super-wave.
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[1]);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V);
                    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVM2);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(evA1M21);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(evA1M12);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[0]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[1]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3[0]);
                    pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3[1]);
                }
            }

            // Distributed deterministic 0..7 reduction of ws_gate_part -> injectGm_ for all waves in the
            // super-wave (fixed per-wave reduction order preserved). Waves whose pack size leaves a
            // sub-32B scalar tail are kept on core 0 to preserve the single-writer tail guarantee.
            if (tiling_->useCombine != 0U) {
                for (uint32_t w = 0U; w < numWaves; ++w) {
                    const uint32_t mWaveStart = mSuperStart + w * mTile;
                    const uint32_t mWaveActual =
                        (mSuperActual - w * mTile < mTile) ? (mSuperActual - w * mTile) : mTile;
                    const bool tailWave = ((mWaveActual * C) % 16U) != 0U;
                    const uint32_t owner = tailWave ? 0U : (w % HcArch20Common::HC20_MAX_CORES);
                    if (owner != coreId_) {
                        continue;
                    }
                    const uint32_t mPad = HcArch20Common::AlignUpU32(mWaveActual, 16U);
                    ReduceGatePartAndRunV1Inject(w, mWaveStart, mWaveActual, mPad, C, invC);
                }
            }

            // Multi-super-wave safety barrier (M > 1024 only): ensure all 8 cores finish reading super-wave ws
            // before the next super-wave's Collaborative V0 overwrites wsXnormBase_.
            if (mSuperStart + mSuperActual < M) {
                AscendC::PipeBarrier<PIPE_ALL>();
                HcPersistentSyncAll(wsBarrierGm_, syncUb_, pipe_, coreId_);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // Core 0 helper: load all 8 cores' G3 partials for wave w in one contiguous DMA, reduce in fixed order 0..7,
    // and run V1 inject activation + store to injectGm_.
    __aicore__ inline void ReduceGatePartAndRunV1Inject(
        uint32_t w, uint32_t mWaveStart, uint32_t mWaveActual, uint32_t mPad, uint32_t C, float invC)
    {
        AscendC::LocalTensor<float> gateAllPartsUb = arenaF_[0]; // <= 8 * 1024 = 8192 floats = 32 KB
        AscendC::LocalTensor<float> accG3Ub = arenaF_[8192];
        AscendC::LocalTensor<float> g3Tmp1 = arenaF_[9216];
        AscendC::LocalTensor<float> g3Tmp2 = arenaF_[10240];
        AscendC::LocalTensor<float> g3Twos = arenaF_[11264];
        AscendC::LocalTensor<half> injectNzHalf = arenaF_[12288].ReinterpretCast<half>();
        AscendC::LocalTensor<half> injectPacked = arenaF_[13312].ReinterpretCast<half>();

        const uint64_t waveOff = static_cast<uint64_t>(w) * gatePartWaveStrideFloats_;
        AscendC::DataCopy(gateAllPartsUb, wsGatePartBase_[waveOff],
                          HcArch20Common::HC20_MAX_CORES * gatePartSlotFloats_);
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint32_t elems = mPad * 16U;
        VecCopyF32(accG3Ub, gateAllPartsUb[0], elems);
        for (uint32_t srcCore = 1U; srcCore < HcArch20Common::HC20_MAX_CORES; ++srcCore) {
            VecAddF32(accG3Ub, accG3Ub, gateAllPartsUb[srcCore * gatePartSlotFloats_], elems);
        }
        RunV1Inject(injectGm_, accG3Ub, g3Tmp1, g3Tmp2, g3Twos, injectNzHalf, injectPacked,
                    gatherOffUb_, mWaveStart, mWaveActual, mPad, C, invC);
    }
    __aicore__ inline void ComputeRowPartition()
    {
        const uint32_t M = tiling_->M;
        const uint32_t usedCores = tiling_->usedCoreNum;
        if (M == 0U || coreId_ >= usedCores) {
            rowStart_ = M;
            rowCount_ = 0U;
            return;
        }
        const uint32_t rowAlign = HcArch20Common::RowAlign(tiling_->C, tiling_->useCombine);
        if (M < rowAlign) {
            if (coreId_ == 0U) {
                rowStart_ = 0U;
                rowCount_ = M;
            } else {
                rowStart_ = M;
                rowCount_ = 0U;
            }
            return;
        }
        const uint32_t chunks = M / rowAlign;
        const uint32_t tailRows = M % rowAlign;
        const uint32_t activeCores = (usedCores < chunks) ? usedCores : chunks;
        if (coreId_ >= activeCores) {
            rowStart_ = M;
            rowCount_ = 0U;
            return;
        }
        const uint32_t baseChunks = chunks / activeCores;
        const uint32_t extraChunks = chunks % activeCores;
        const uint32_t startChunk = coreId_ * baseChunks + ((coreId_ < extraChunks) ? coreId_ : extraChunks);
        const uint32_t myChunks = baseChunks + ((coreId_ < extraChunks) ? 1U : 0U);
        rowStart_ = startChunk * rowAlign;
        rowCount_ = myChunks * rowAlign;
        if (coreId_ == activeCores - 1U) {
            rowCount_ += tailRows;
        }
    }

    __aicore__ inline void ProcessWave(uint32_t mWaveStart, uint32_t mActual)
    {
        const uint32_t D = tiling_->D;
        const uint32_t R = tiling_->R;
        const uint32_t H = tiling_->H;
        const uint32_t C = tiling_->C;
        const uint32_t kChunk = tiling_->kChunk;
        const uint32_t hTile = tiling_->hTile;
        const uint32_t mPad = HcArch20Common::AlignUpU32(mActual, 16U);
        const float invC = 1.0f / static_cast<float>(static_cast<int32_t>(C));

        // ---- Stage V0: Per-channel GemmaRMSNorm -> wsXnormCore_ in NZ [D/16, mPad, 16] ----
        {
            AscendC::LocalTensor<half> xInUb = arenaF_[0].ReinterpretCast<half>();
            AscendC::LocalTensor<float> xF32Ub = arenaF_[1024];
            AscendC::LocalTensor<float> sqUb = arenaF_[3072];
            AscendC::LocalTensor<float> gammaUb = arenaF_[5120];
            AscendC::LocalTensor<half> out16Ub = arenaF_[7168].ReinterpretCast<half>();
            AscendC::LocalTensor<half> zeroPadUb = arenaF_[8192].ReinterpretCast<half>();
            AscendC::LocalTensor<float> tmpRedUb = arenaF_[16384];
            AscendC::LocalTensor<float> sumUb = arenaF_[16640];
            AscendC::LocalTensor<float> onesSmallUb = arenaF_[16704];
            AscendC::LocalTensor<float> meanSmallUb = arenaF_[16768];
            AscendC::LocalTensor<float> invSmallUb = arenaF_[16832];
            RunV0RmsNorm(xGm_, gammaGm_, wsXnormCore_, xInUb, xF32Ub, sqUb, gammaUb, out16Ub, zeroPadUb,
                         tmpRedUb, sumUb, onesSmallUb, meanSmallUb, invSmallUb,
                         mWaveStart, mActual, mPad, D, H, C, tiling_->eps, tiling_->hasGamma);
        }

        // ---- Stage G1 (down) + G3 (inject) + V1 (SiLU & 2*sigmoid) ----
        // Process R in 256-col super-tiles (2 * baseN=128) sharing each K-chunk of wsXnormCore_ in L1;
        // on the first super-tile (nBase == 0), also run G3 sharing the exact same A chunk in L1!
        {
            AscendC::LocalTensor<half> bStageUb = arenaF_[0].ReinterpretCast<half>();
            AscendC::LocalTensor<float> acc0Ub = arenaF_[16384];
            AscendC::LocalTensor<float> acc1Ub = arenaF_[24576];
            AscendC::LocalTensor<float> accG3Ub = arenaF_[32768];
            AscendC::LocalTensor<float> tmp1Ub = arenaF_[0];
            AscendC::LocalTensor<float> tmp2Ub = arenaF_[8192];
            AscendC::LocalTensor<half> downOut16Ub = cUb_[0].ReinterpretCast<half>();

            const uint32_t nSuper = HcArch20Common::HC20_BASE_N * 2U; // 256
            for (uint32_t nBase = 0U; nBase < R; nBase += nSuper) {
                const uint32_t n0 = nBase;
                const uint32_t n0Actual = (R - n0 < HcArch20Common::HC20_BASE_N)
                    ? (R - n0) : HcArch20Common::HC20_BASE_N;
                const uint32_t n1 = nBase + HcArch20Common::HC20_BASE_N;
                const bool hasN1 = (n1 < R);
                const uint32_t n1Actual = hasN1
                    ? ((R - n1 < HcArch20Common::HC20_BASE_N) ? (R - n1) : HcArch20Common::HC20_BASE_N)
                    : 0U;
                const bool runG3 = (nBase == 0U) && (tiling_->useCombine != 0U);

                for (uint32_t k0 = 0U; k0 < D; k0 += kChunk) {
                    const uint32_t kActual = (D - k0 < kChunk) ? (D - k0) : kChunk;
                    const bool isFirstK = (k0 == 0U);
                    cube_.LoadNzToA1(wsXnormCore_, k0, mPad, kActual);
                    cube_.RunDownGemm(wDownGm_, bStageUb, cUb_, acc0Ub,
                                      mActual, mPad, n0, n0Actual, k0, kActual, D, isFirstK);
                    if (hasN1) {
                        cube_.RunDownGemm(wDownGm_, bStageUb, cUb_, acc1Ub,
                                          mActual, mPad, n1, n1Actual, k0, kActual, D, isFirstK);
                    }
                    if (runG3) {
                        cube_.RunGateGemm(wGateGm_, bStageUb, cUb_, accG3Ub,
                                          mActual, mPad, C, k0, kActual, D, isFirstK);
                    }
                }

                // V1 SiLU on n0 slice -> contiguous NZ store to wsDownCore_[n0 * mPad]
                const uint32_t n0Pad = HcArch20Common::AlignUpU32(n0Actual, 16U);
                RunV1Silu(downOut16Ub, acc0Ub, tmp1Ub, tmp2Ub, mActual, mPad, n0Pad, invC);
                AscendC::DataCopy(wsDownCore_[static_cast<uint64_t>(n0) * mPad], downOut16Ub, mPad * n0Pad);
                AscendC::PipeBarrier<PIPE_ALL>();

                if (hasN1) {
                    const uint32_t n1Pad = HcArch20Common::AlignUpU32(n1Actual, 16U);
                    RunV1Silu(downOut16Ub, acc1Ub, tmp1Ub, tmp2Ub, mActual, mPad, n1Pad, invC);
                    AscendC::DataCopy(wsDownCore_[static_cast<uint64_t>(n1) * mPad], downOut16Ub, mPad * n1Pad);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                if (runG3) {
                    AscendC::LocalTensor<float> g3Tmp1 = arenaF_[0];
                    AscendC::LocalTensor<float> g3Tmp2 = arenaF_[1024];
                    AscendC::LocalTensor<float> g3Twos = arenaF_[2048];
                    AscendC::LocalTensor<half> injectNzHalf = arenaF_[3072].ReinterpretCast<half>();
                    AscendC::LocalTensor<half> injectPacked = arenaF_[4096].ReinterpretCast<half>();
                    RunV1Inject(injectGm_, accG3Ub, g3Tmp1, g3Tmp2, g3Twos, injectNzHalf, injectPacked,
                                gatherOffUb_, mWaveStart, mActual, mPad, C, invC);
                }
            }
        }

        // ---- Stage G2 (up) + V2 (sigmoid * xNorm channel mean -> mixed) ----
        {
            AscendC::LocalTensor<half> bStageUb = arenaF_[0].ReinterpretCast<half>();
            AscendC::LocalTensor<float> mixAccUb = arenaF_[16384];
            AscendC::LocalTensor<float> upAccUb = arenaF_[24576];
            AscendC::LocalTensor<float> xnF32Ub = arenaF_[32768];
            AscendC::LocalTensor<float> onesUb = arenaF_[36864];
            AscendC::LocalTensor<float> tmpUb = arenaF_[0];
            AscendC::LocalTensor<half> xn16Ub = arenaF_[4096].ReinterpretCast<half>();
            AscendC::LocalTensor<half> out16Ub = arenaF_[8192].ReinterpretCast<half>();

            const uint32_t onesCount = (mPad * hTile < 4096U) ? (mPad * hTile) : 4096U;
            AscendC::Duplicate(onesUb, 1.0f, onesCount);
            AscendC::PipeBarrier<PIPE_ALL>();

            const bool singleK = (R <= kChunk);
            if (singleK) {
                // Keep full down_act [R/16, mPad, 16] resident in L1 a1Local_ across all (h0, ch).
                cube_.LoadNzToA1(wsDownCore_, 0U, mPad, R);
            }

            for (uint32_t h0 = 0U; h0 < H; h0 += hTile) {
                const uint32_t hActual = (H - h0 < hTile) ? (H - h0) : hTile;
                for (uint32_t ch = 0U; ch < C; ++ch) {
                    const uint32_t d0 = ch * H + h0;
                    cube_.RunUpGemm(wsDownCore_, wUpGm_, bStageUb, cUb_, upAccUb,
                                    d0, mActual, mPad, hActual, R, kChunk, singleK);
                    if (singleK) {
                        VecCopyF32(upAccUb, cUb_, mPad * hActual);
                    }
                    RunV2SigmoidMixChannel(mixAccUb, upAccUb, xn16Ub, xnF32Ub, onesUb, tmpUb,
                                           wsXnormCore_, d0, mActual, mPad, hActual, (ch == 0U));
                }
                RunV2StoreMixed(mixedGm_, mixAccUb, out16Ub, mWaveStart, mActual, mPad, h0, hActual, H, invC);
            }
        }
    }

    const TextGatedResidualArch20TilingData* tiling_ = nullptr;
    AscendC::TPipe* pipe_ = nullptr;
    uint32_t coreId_ = 0U;
    uint32_t rowStart_ = 0U;
    uint32_t rowCount_ = 0U;

    // Path B N-split partition & workspace strides
    uint32_t rStart_ = 0U;
    uint32_t rCore_ = 0U;
    uint32_t hStart_ = 0U;
    uint32_t hCore_ = 0U;
    uint64_t xnormWaveStrideElems_ = 0ULL;
    uint64_t downWaveStrideElems_ = 0ULL;
    uint32_t gatePartSlotFloats_ = 0U;
    uint32_t gatePartWaveStrideFloats_ = 0U;

    AscendC::TBuf<AscendC::TPosition::VECIN> cUbBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> arenaBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gatherOffBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> syncUbBuf_;
    AscendC::LocalTensor<float> cUb_;
    AscendC::LocalTensor<float> arenaF_;
    AscendC::LocalTensor<uint32_t> gatherOffUb_;
    AscendC::LocalTensor<int32_t> syncUb_;
    bool gateChunkStaged_ = false;

    AscendC::GlobalTensor<half> xGm_;
    AscendC::GlobalTensor<half> wDownGm_;
    AscendC::GlobalTensor<half> wUpGm_;
    AscendC::GlobalTensor<half> wGateGm_;
    AscendC::GlobalTensor<float> gammaGm_;
    AscendC::GlobalTensor<half> mixedGm_;
    AscendC::GlobalTensor<half> injectGm_;
    AscendC::GlobalTensor<half> wsXnormCore_;
    AscendC::GlobalTensor<half> wsDownCore_;
    AscendC::GlobalTensor<int32_t> wsBarrierGm_;
    AscendC::GlobalTensor<half> wsXnormBase_;
    AscendC::GlobalTensor<half> wsDownBase_;
    AscendC::GlobalTensor<float> wsGatePartBase_;

    HcCubeEngine cube_;
};

// Default variant class (TILING_KEY 0): exact fp32 V2 path, keeping baseline-safe behavior for
// generic / decode / small-medium batched shapes and all Path A shapes.
class TextGatedResidualArch20 : public TextGatedResidualArch20Base {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR wDown, GM_ADDR wUp, GM_ADDR wGate, GM_ADDR gamma,
        GM_ADDR mixed, GM_ADDR inject, GM_ADDR userWs,
        const TextGatedResidualArch20TilingData* tiling, AscendC::TPipe* pipe)
    {
        InitBase(x, wDown, wUp, wGate, gamma, mixed, inject, userWs, tiling, pipe);
    }

    __aicore__ inline void Process()
    {
        ProcessImpl<false>();
    }
};

// Specialized large-M / prefill variant class (TILING_KEY 1): half-precision Counter V2 chain
// with FMA-refined reciprocal + mixed vmla and double-buffered xn16 prefetch.
class TextGatedResidualArch20HalfV2 : public TextGatedResidualArch20Base {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR wDown, GM_ADDR wUp, GM_ADDR wGate, GM_ADDR gamma,
        GM_ADDR mixed, GM_ADDR inject, GM_ADDR userWs,
        const TextGatedResidualArch20TilingData* tiling, AscendC::TPipe* pipe)
    {
        InitBase(x, wDown, wUp, wGate, gamma, mixed, inject, userWs, tiling, pipe);
    }

    __aicore__ inline void Process()
    {
        ProcessImpl<true>();
    }
};

__aicore__ inline void RunTextGatedResidualArch20(
    GM_ADDR x, GM_ADDR wDown, GM_ADDR wUp, GM_ADDR wGate, GM_ADDR gamma,
    GM_ADDR mixed, GM_ADDR inject, GM_ADDR userWs,
    const TextGatedResidualArch20TilingData* tiling, AscendC::TPipe* pipe)
{
    TextGatedResidualArch20 op;
    op.Init(x, wDown, wUp, wGate, gamma, mixed, inject, userWs, tiling, pipe);
    op.Process();
}

__aicore__ inline void RunTextGatedResidualArch20HalfV2(
    GM_ADDR x, GM_ADDR wDown, GM_ADDR wUp, GM_ADDR wGate, GM_ADDR gamma,
    GM_ADDR mixed, GM_ADDR inject, GM_ADDR userWs,
    const TextGatedResidualArch20TilingData* tiling, AscendC::TPipe* pipe)
{
    TextGatedResidualArch20HalfV2 op;
    op.Init(x, wDown, wUp, wGate, gamma, mixed, inject, userWs, tiling, pipe);
    op.Process();
}

} // namespace HcArch20

#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
#endif // TEXT_GATED_RESIDUAL_ARCH20_H
