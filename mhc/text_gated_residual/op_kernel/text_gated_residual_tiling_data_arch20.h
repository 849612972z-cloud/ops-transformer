/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_TILING_DATA_ARCH20_H
#define TEXT_GATED_RESIDUAL_TILING_DATA_ARCH20_H

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 2002)

#include <cstddef>
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#if defined(__NPU_ARCH__)
#define HC_ARCH20_FUNC __aicore__ inline
#else
#define HC_ARCH20_FUNC inline
#endif

// Standalone naturally aligned POD tiling struct for Ascend310P3 (DAV_2002).
// Shared byte-for-byte between host (op_host/text_gated_residual_tiling.cpp) and
// device (op_kernel/text_gated_residual.cpp, op_kernel/arch20/*).
// Guarded so arch22/arch35 keep the 128-byte TextGatedResidualTilingData untouched.
struct TextGatedResidualArch20TilingData {
    uint32_t M = 0;
    uint32_t D = 0;
    uint32_t R = 0;
    uint32_t H = 0;
    uint32_t C = 0;
    uint32_t usedCoreNum = 0;
    uint32_t mTile = 0;
    uint32_t hTile = 0;
    uint32_t kChunk = 0;
    uint32_t useCombine = 0;
    uint32_t hasGamma = 0;
    uint32_t pathMode = 0;
    // weightLayout ABI marker: 0 = standard ND weights (default), 1 = prepacked down/up
    // (Ascend310P DAV_2002 exact Qwen4 geometry only; w_gate stays standard ND).
    uint32_t reserved0 = 0;
    float eps = 0.0f;
    alignas(8) uint8_t mmTiling[sizeof(AscendC::tiling::TCubeTiling)] = {};
    // Persistent device-side Path B SyncAll barrier area. Allocated once per device by host tiling and
    // reused across launches (uniform-increment software barrier), so the host no longer clears a per-call
    // workspace barrier with aclrtMemsetAsync. Host tiling always populates it for Path B.
    alignas(8) uint64_t barrierBufAddr = 0ULL;
    uint32_t barrierSlot = 0u;
    uint32_t barrierReserved = 0u;
};

static_assert(offsetof(TextGatedResidualArch20TilingData, M) == 0, "M offset");
static_assert(offsetof(TextGatedResidualArch20TilingData, reserved0) == 48, "reserved0 offset");
static_assert(offsetof(TextGatedResidualArch20TilingData, eps) == 52, "eps offset");
static_assert(offsetof(TextGatedResidualArch20TilingData, mmTiling) == 56, "mmTiling must be 8-byte aligned at 56");
static_assert(sizeof(TextGatedResidualArch20TilingData) == 56 + sizeof(AscendC::tiling::TCubeTiling) + 16,
              "unexpected padding in TextGatedResidualArch20TilingData");
static_assert(offsetof(TextGatedResidualArch20TilingData, barrierBufAddr) == 56 + sizeof(AscendC::tiling::TCubeTiling),
              "barrierBufAddr must directly follow mmTiling");
static_assert(alignof(TextGatedResidualArch20TilingData) == 8, "struct alignment must be 8");

namespace HcArch20Common {
static constexpr uint32_t HC20_MAX_CORES = 8U;
static constexpr uint32_t HC20_M_TILE_PATH_A = 64U;
static constexpr uint32_t HC20_H_TILE_PATH_A = 128U;
static constexpr uint32_t HC20_K_CHUNK_MAX = 1024U;
static constexpr uint32_t HC20_BASE_N = 128U;
static constexpr uint32_t HC20_BASE_K = 64U;
static constexpr uint32_t HC20_WS_ALIGN_BYTES = 512U;
static constexpr uint32_t HC20_PATH_A_MSPLIT = 0U;
static constexpr uint32_t HC20_PATH_B_NSPLIT = 1U;

static constexpr uint32_t HC20_M_SUPER_MAX = 1024U;
static constexpr uint32_t HC20_PATH_B_DECODE_MAX_M = 4U;
static constexpr uint32_t HC20_PATH_B_DECODE_UB_MAX_BYTES = 64U * 1024U;
static constexpr uint32_t HC20_PATH_B_L1_B_BYTES = 512U * 1024U;
static constexpr uint32_t HC20_PATH_B_L1_GATE_BYTES = 32U * 1024U;
static constexpr uint32_t HC20_PATH_B_BARRIER_BYTES = 512U;
static constexpr uint32_t HC20_PATH_B_SYNC_INTS = HC20_MAX_CORES * 8U; // 64 int32 = 256 B
static constexpr uint64_t HC20_RESERVED_WS_BYTES = 2ULL * 1024ULL * 1024ULL;

HC_ARCH20_FUNC uint32_t AlignUpU32(uint32_t value, uint32_t align)
{
    return (value + align - 1U) / align * align;
}

HC_ARCH20_FUNC uint64_t AlignUpU64(uint64_t value, uint64_t align)
{
    return (value + align - 1ULL) / align * align;
}

HC_ARCH20_FUNC uint32_t GcdU32(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

HC_ARCH20_FUNC uint32_t RowAlign(uint32_t channels, uint32_t useCombine)
{
    if (useCombine == 0U || channels == 0U) {
        return 1U;
    }
    return 16U / GcdU32(16U, channels);
}

HC_ARCH20_FUNC void Partition16(uint32_t totalDim, uint32_t coreId, uint32_t coreNum,
                                uint32_t& startOut, uint32_t& lenOut)
{
    const uint32_t fracs = totalDim / 16U;
    const uint32_t base = fracs / coreNum;
    const uint32_t rem = fracs % coreNum;
    const uint32_t startFrac = coreId * base + ((coreId < rem) ? coreId : rem);
    const uint32_t lenFrac = base + ((coreId < rem) ? 1U : 0U);
    startOut = startFrac * 16U;
    lenOut = lenFrac * 16U;
}

HC_ARCH20_FUNC uint32_t MaxPartition16(uint32_t totalDim, uint32_t coreNum)
{
    const uint32_t fracs = totalDim / 16U;
    return ((fracs + coreNum - 1U) / coreNum) * 16U;
}

HC_ARCH20_FUNC bool IsPathBEligible(uint32_t usedCoreNum, uint32_t C, uint32_t H, uint32_t R)
{
    if (usedCoreNum != HC20_MAX_CORES) {
        return false;
    }
    if (R < 128U || (R % 16U != 0U) || R > HC20_K_CHUNK_MAX) {
        return false;
    }
    if (H < 128U || (H % 16U != 0U)) {
        return false;
    }
    const uint64_t D = static_cast<uint64_t>(C) * static_cast<uint64_t>(H);
    const uint32_t maxRCore = MaxPartition16(R, HC20_MAX_CORES);
    const uint32_t maxHCore = MaxPartition16(H, HC20_MAX_CORES);
    const uint64_t wDownCoreBytes = static_cast<uint64_t>(maxRCore) * D * sizeof(uint16_t);
    const uint64_t wUpCoreBytes =
        static_cast<uint64_t>(C) * static_cast<uint64_t>(maxHCore) * static_cast<uint64_t>(R) * sizeof(uint16_t);
    return (wDownCoreBytes <= static_cast<uint64_t>(HC20_PATH_B_L1_B_BYTES)) &&
           (wUpCoreBytes <= static_cast<uint64_t>(HC20_PATH_B_L1_B_BYTES));
}

HC_ARCH20_FUNC uint32_t SelectPathBMTile(uint32_t M)
{
    if (M <= 16U) {
        return 16U;
    }
    if (M <= 32U) {
        return 32U;
    }
    return 64U;
}

HC_ARCH20_FUNC uint32_t PathBWaveCap(uint32_t M, uint32_t mTile)
{
    const uint32_t mSuperCap = (M < HC20_M_SUPER_MAX) ? M : HC20_M_SUPER_MAX;
    if (mSuperCap == 0U) {
        return 0U;
    }
    return (mSuperCap + mTile - 1U) / mTile;
}

HC_ARCH20_FUNC uint64_t XnormSliceBytes(uint32_t mTile, uint32_t D)
{
    return AlignUpU64(static_cast<uint64_t>(mTile) * static_cast<uint64_t>(D) * sizeof(uint16_t),
                      static_cast<uint64_t>(HC20_WS_ALIGN_BYTES));
}

HC_ARCH20_FUNC uint64_t DownSliceBytes(uint32_t mTile, uint32_t R)
{
    return AlignUpU64(static_cast<uint64_t>(mTile) * static_cast<uint64_t>(R) * sizeof(uint16_t),
                      static_cast<uint64_t>(HC20_WS_ALIGN_BYTES));
}

HC_ARCH20_FUNC uint64_t PerCoreWorkspaceBytes(uint32_t mTile, uint32_t D, uint32_t R)
{
    return XnormSliceBytes(mTile, D) + DownSliceBytes(mTile, R);
}

HC_ARCH20_FUNC uint64_t TotalPathAWorkspaceBytes(uint32_t usedCoreNum, uint32_t mTile, uint32_t D, uint32_t R)
{
    return static_cast<uint64_t>(usedCoreNum) * PerCoreWorkspaceBytes(mTile, D, R);
}

HC_ARCH20_FUNC uint32_t PathBGatePartSlotFloats(uint32_t mTile)
{
    return mTile * 16U;
}

HC_ARCH20_FUNC uint64_t PathBGatePartWaveBytes(uint32_t mTile)
{
    return AlignUpU64(static_cast<uint64_t>(HC20_MAX_CORES) * static_cast<uint64_t>(PathBGatePartSlotFloats(mTile)) *
                          sizeof(float),
                      static_cast<uint64_t>(HC20_WS_ALIGN_BYTES));
}

HC_ARCH20_FUNC uint64_t PathBBarrierOffset()
{
    return 0ULL;
}

HC_ARCH20_FUNC uint64_t PathBXnormOffset()
{
    return static_cast<uint64_t>(HC20_PATH_B_BARRIER_BYTES);
}

HC_ARCH20_FUNC uint64_t PathBDownOffset(uint32_t M, uint32_t mTile, uint32_t D)
{
    const uint64_t numWaves = static_cast<uint64_t>(PathBWaveCap(M, mTile));
    return PathBXnormOffset() + numWaves * XnormSliceBytes(mTile, D);
}

HC_ARCH20_FUNC uint64_t PathBGatePartOffset(uint32_t M, uint32_t mTile, uint32_t D, uint32_t R)
{
    const uint64_t numWaves = static_cast<uint64_t>(PathBWaveCap(M, mTile));
    return PathBDownOffset(M, mTile, D) + numWaves * DownSliceBytes(mTile, R);
}

HC_ARCH20_FUNC uint64_t TotalPathBWorkspaceBytes(uint32_t M, uint32_t mTile, uint32_t D, uint32_t R,
                                                 uint32_t useCombine)
{
    const uint64_t numWaves = static_cast<uint64_t>(PathBWaveCap(M, mTile));
    uint64_t total = PathBGatePartOffset(M, mTile, D, R);
    if (useCombine != 0U) {
        total += numWaves * PathBGatePartWaveBytes(mTile);
    }
    return total;
}
} // namespace HcArch20Common

#undef HC_ARCH20_FUNC

#endif // !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 2002)
#endif // TEXT_GATED_RESIDUAL_TILING_DATA_ARCH20_H
