/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "text_gated_residual_tiling.h"
#include "../op_kernel/catlass_hc_forward_mul_sum_tiling_data.h"
#include "../op_kernel/text_gated_residual_tiling_data_arch20.h"
#include "platform/soc_spec.h"
#include "log/log.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <initializer_list>
#include <dlfcn.h>
#include <mutex>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace {
constexpr int64_t HC_ACTIVATION_RANK = 3;
constexpr int64_t HC_WEIGHT_RANK = 2;
constexpr int64_t HC_FEATURE_DIM = 2;
constexpr int64_t HC_DTYPE_BF16 = 2;
constexpr int64_t HC_WORKSPACE_ALIGN_PADDING = 15;
// Persistent device-side SyncAll flag pool (DAV_2002 Path B). 64 slots x 512 B; allocated and zeroed once
// per device via the CANN runtime resolved lazily (liboptiling does not link ascendcl directly). Each tiling
// instance takes one slot; counters only ever increase uniformly by 1 per barrier across all 8 cores, so the
// slots never need to be cleared again after the one-time zero.
constexpr uint32_t TGR_BARRIER_SLOTS = 64U;
constexpr uint64_t TGR_BARRIER_SLOT_BYTES = 512ULL;
constexpr uint32_t TGR_BARRIER_MAX_DEVICES = 32U;
using TgrAclrtMallocFn = int (*)(void**, size_t, int);
using TgrAclrtMemsetFn = int (*)(void*, size_t, int32_t, size_t);
using TgrAclrtGetDeviceFn = int (*)(int32_t*);
struct TgrBarrierPool {
    void* base = nullptr;
    uint32_t nextSlot = 0U;
};
TgrBarrierPool g_tgrBarrierPools[TGR_BARRIER_MAX_DEVICES];
std::mutex g_tgrBarrierPoolMutex;

template <typename Fn>
Fn TgrResolveAclSymbol(const char* name)
{
    static void* handle = []() -> void* {
        void* h = dlopen("libascendcl.so", RTLD_LAZY | RTLD_NOLOAD);
        if (h == nullptr) {
            h = dlopen("libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
        }
        return h;
    }();
    if (handle == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<Fn>(dlsym(handle, name));
}

// Resolve the three ACL runtime entry points once per process instead of dlsym-ing them on
// every tiling call (tiling runs once per distinct config/launch on the host critical path).
struct TgrAclrtFns {
    TgrAclrtGetDeviceFn getDev = nullptr;
    TgrAclrtMallocFn mallocFn = nullptr;
    TgrAclrtMemsetFn memsetFn = nullptr;
};

const TgrAclrtFns& TgrGetAclrtFns()
{
    static const TgrAclrtFns fns = []() {
        TgrAclrtFns resolved;
        resolved.getDev = TgrResolveAclSymbol<TgrAclrtGetDeviceFn>("aclrtGetDevice");
        resolved.mallocFn = TgrResolveAclSymbol<TgrAclrtMallocFn>("aclrtMalloc");
        resolved.memsetFn = TgrResolveAclSymbol<TgrAclrtMemsetFn>("aclrtMemset");
        return resolved;
    }();
    return fns;
}

bool TgrEnsureBarrierSlot(uint64_t& addrOut, uint32_t& slotOut)
{
    const TgrAclrtFns& fns = TgrGetAclrtFns();
    if (fns.getDev == nullptr || fns.mallocFn == nullptr || fns.memsetFn == nullptr) {
        OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                               "DAV_2002 persistent barrier: ACL runtime symbols unavailable.");
        return false;
    }
    int32_t devId = -1;
    if (fns.getDev(&devId) != 0 || devId < 0 || static_cast<uint32_t>(devId) >= TGR_BARRIER_MAX_DEVICES) {
        OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                               "DAV_2002 persistent barrier: aclrtGetDevice failed (dev=%d).", devId);
        return false;
    }
    std::lock_guard<std::mutex> lock(g_tgrBarrierPoolMutex);
    TgrBarrierPool& pool = g_tgrBarrierPools[devId];
    if (pool.base == nullptr) {
        const size_t totalBytes =
            static_cast<size_t>(TGR_BARRIER_SLOTS) * static_cast<size_t>(TGR_BARRIER_SLOT_BYTES);
        void* ptr = nullptr;
        if (fns.mallocFn(&ptr, totalBytes, 0) != 0 || ptr == nullptr) {
            OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 persistent barrier: aclrtMalloc failed.");
            return false;
        }
        if (fns.memsetFn(ptr, totalBytes, 0, totalBytes) != 0) {
            OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 persistent barrier: aclrtMemset failed.");
            return false;
        }
        pool.base = ptr;
    }
    slotOut = pool.nextSlot;
    pool.nextSlot = (pool.nextSlot + 1U) % TGR_BARRIER_SLOTS;
    addrOut = reinterpret_cast<uint64_t>(pool.base) + static_cast<uint64_t>(slotOut) * TGR_BARRIER_SLOT_BYTES;
    return true;
}

// Host metadata cache for the DAV_2002 tiling result. Tiling is a pure function of the op geometry,
// attrs and AIC core count; caching it skips MatmulApiTiling construction/GetTiling and platform
// queries on repeated launches. The barrier slot is refreshed on every call (never cached) so
// distinct tiling instances keep landing on distinct persistent barrier slots.
struct TgrArch20TilingKey {
    int64_t B = 0;
    int64_t S = 0;
    uint32_t M = 0;
    uint32_t D = 0;
    uint32_t R = 0;
    uint32_t H = 0;
    uint32_t C = 0;
    uint32_t useCombine = 0;
    uint32_t hasGamma = 0;
    uint32_t needBackward = 0;
    uint32_t aicNum = 0;
    uint32_t epsBits = 0;
    int64_t weightLayout = 0;

    bool operator==(const TgrArch20TilingKey& other) const
    {
        return B == other.B && S == other.S && M == other.M && D == other.D && R == other.R && H == other.H &&
               C == other.C && useCombine == other.useCombine && hasGamma == other.hasGamma &&
               needBackward == other.needBackward && aicNum == other.aicNum && epsBits == other.epsBits &&
               weightLayout == other.weightLayout;
    }
};

struct TgrArch20TilingCacheEntry {
    TgrArch20TilingKey key{};
    TextGatedResidualArch20TilingData tiling{};
    uint32_t usedCoreNum = 0U;
    uint64_t workspaceBytes = 0ULL;
    bool valid = false;
};

constexpr uint32_t TGR_ARCH20_TILING_CACHE_CAP = 16U;
thread_local TgrArch20TilingCacheEntry g_tgrArch20TilingCache[TGR_ARCH20_TILING_CACHE_CAP];
thread_local uint32_t g_tgrArch20TilingCacheSize = 0U;
thread_local uint32_t g_tgrArch20TilingCacheNext = 0U;

TgrArch20TilingCacheEntry* TgrFindArch20TilingCache(const TgrArch20TilingKey& key)
{
    for (uint32_t i = 0; i < g_tgrArch20TilingCacheSize; ++i) {
        TgrArch20TilingCacheEntry& entry = g_tgrArch20TilingCache[i];
        if (entry.valid && entry.key == key) {
            return &entry;
        }
    }
    return nullptr;
}

TgrArch20TilingCacheEntry* TgrStoreArch20TilingCache(const TgrArch20TilingKey& key)
{
    TgrArch20TilingCacheEntry* entry = nullptr;
    if (g_tgrArch20TilingCacheSize < TGR_ARCH20_TILING_CACHE_CAP) {
        entry = &g_tgrArch20TilingCache[g_tgrArch20TilingCacheSize++];
    } else {
        entry = &g_tgrArch20TilingCache[g_tgrArch20TilingCacheNext];
        g_tgrArch20TilingCacheNext = (g_tgrArch20TilingCacheNext + 1U) % TGR_ARCH20_TILING_CACHE_CAP;
    }
    entry->key = key;
    entry->valid = true;
    return entry;
}
} // namespace

namespace optiling {
namespace {
constexpr size_t INPUT_X = 0;
constexpr size_t INPUT_W_DOWN = 1;
constexpr size_t INPUT_W_UP = 2;
constexpr size_t INPUT_W_GATE = 3;
constexpr size_t INPUT_GAMMA = 4;
constexpr size_t ATTR_CHANNELS = 0;
constexpr size_t ATTR_EPS = 1;
constexpr size_t ATTR_NEED_BACKWARD = 2;
constexpr size_t ATTR_WEIGHT_LAYOUT = 3;
constexpr int64_t HC_WEIGHT_LAYOUT_STANDARD = 0;
constexpr int64_t HC_WEIGHT_LAYOUT_PACKED_DOWN_UP = 1;
// Exact Qwen4 geometry for the prepacked down/up layout: C=4, H=2048, D=8192, R=256
// with the 8-core Path B N-split (rCore=32, hCore=256, hTile=128, kChunk=1024).
constexpr uint32_t HC_PACKED_C = 4u;
constexpr uint32_t HC_PACKED_H = 2048u;
constexpr uint32_t HC_PACKED_D = 8192u;
constexpr uint32_t HC_PACKED_R = 256u;
// Shape specialization (P-ShapeSpec-01 / TILING_KEY):
//   key 0 (default)  -> exact fp32 V2 path, used for decode, small/medium shapes and general geometries.
//   key 1 (HalfV2)   -> half-precision Counter V2 chain + FMA-refined reciprocal + mixed vmla +
//                       double-buffered xn16 prefetch, dispatched only for the Qwen4 Path B prefill
//                       geometry with M >= 128 (T128/T256/T1024), where kernel-level msprof showed a
//                       consistent 2.3-2.8% kernel/vec-time win over the exact fp32 path.
constexpr uint32_t HC_HALF_V2_MIN_M = 128u;
constexpr uint32_t HC_HALF_V2_C = 4u;
constexpr uint32_t HC_HALF_V2_H = 2048u;
constexpr uint32_t HC_HALF_V2_D = 8192u;
constexpr uint32_t HC_HALF_V2_R = 256u;
constexpr uint32_t M_TASK_LARGE = HC_MTASK_LARGE;
constexpr uint32_t M_TASK_SMALL = HC_MTASK_SMALL;
constexpr uint32_t L1_M_SMALL = HC_L1M_SMALL;
constexpr uint32_t SMALL_M_THRESH = HC_SMALL_M_THRESH;
// A2：行任务 128 之后，小路径约 0.42µs/行，大路径在核没铺满时停在 430–450µs。
// M=896 小路径更快（407 vs 443），M=1024 大路径更快（433 vs 461）。
constexpr uint32_t SMALL_M_THRESH_A2 = 1024;
constexpr uint32_t A2_MODEL_FULL_B_M_MAX = 384;
constexpr uint32_t A2_MODEL_SMALL_M_MAX = 8192;
constexpr uint32_t L1_N0_LARGE = HC_L1N0_LARGE;
constexpr uint32_t L1_N0_LARGE_A2 = 256;
constexpr uint32_t L1_N1 = HC_L1N1;

bool AddProduct(int64_t& total, std::initializer_list<int64_t> factors)
{
    int64_t product = 1;
    for (int64_t factor : factors) {
        if (factor < 0 || (factor != 0 && product > INT64_MAX / factor)) {
            return false;
        }
        product *= factor;
    }
    if (total > INT64_MAX - product) {
        return false;
    }
    total += product;
    return true;
}

bool CheckedWorkspaceBytes(const HcForwardMulSumTilingData& t, bool isA2, bool fusedSmall, int64_t& bytes)
{
    bytes = 0;
    const int64_t m = t.M, d = t.D, r = t.R, cores = t.usedAic, task = t.mTask;
    const int64_t rawCols = r + t.nWsGate;
    if (fusedSmall) {
        return AddProduct(bytes, {m, d + r, t.szT}) && AddProduct(bytes, {2, m, rawCols, t.szT}) &&
               AddProduct(bytes, {2, m, rawCols, 4, t.splitkFactor}) &&
               (t.needBackward || AddProduct(bytes, {m, d, t.szT}));
    }
    const bool ring = t.smallN == 0;
    if (!AddProduct(bytes, {ring ? cores : 1, ring ? 3 : 1, ring ? task : m, d, t.szT}) ||
        !AddProduct(bytes, {ring ? cores : 1, ring ? 2 : 1, ring ? task : m, r, t.szT})) {
        return false;
    }
    if (isA2) {
        if (!AddProduct(bytes, {ring ? cores : 1, 2, ring ? t.L1M0 : task, r + HcC0GateCols(t), 4})) {
            return false;
        }
        if (t.smallN != 0 && t.splitkFactor > 1 && !AddProduct(bytes, {2, task, HcTilingNWs(t), 4, t.splitkFactor})) {
            return false;
        }
    } else if (!AddProduct(bytes, {cores, t.L1M0, HcA5TilingNWs(t), t.szT, 2})) {
        return false;
    }
    return t.needBackward || AddProduct(bytes, {m, d, t.szT});
}

ge::graphStatus Tiling4TextGatedResidualDav2002(gert::TilingContext* context,
                                                platform_ascendc::PlatformAscendC& ascendcPlatform,
                                                int64_t B, int64_t S, uint32_t M, uint32_t D, uint32_t R, uint32_t H,
                                                uint32_t C, bool hasWGate, uint32_t needBackward, float eps,
                                                int64_t weightLayout)
{
    OP_CHECK_IF(needBackward != 0u,
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 does not support need_backward=true."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(C < 2u || C > 10u || H < 16u || (H % 16u != 0u) || R < 16u || (R % 16u != 0u),
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                       "DAV_2002 requires 2<=C<=10, H>=16 (H%16==0), R>=16 (R%16==0)."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightLayout != HC_WEIGHT_LAYOUT_STANDARD && weightLayout != HC_WEIGHT_LAYOUT_PACKED_DOWN_UP,
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                       "weight_layout must be 0 (standard ND) or 1 (prepacked down/up), got %lld.",
                                       static_cast<long long>(weightLayout)),
                return ge::GRAPH_FAILED);

    const auto* xDesc = context->GetInputDesc(INPUT_X);
    const auto* wdDesc = context->GetInputDesc(INPUT_W_DOWN);
    const auto* wuDesc = context->GetInputDesc(INPUT_W_UP);
    OP_CHECK_IF(xDesc == nullptr || wdDesc == nullptr || wuDesc == nullptr ||
                    xDesc->GetDataType() != ge::DT_FLOAT16 || wdDesc->GetDataType() != ge::DT_FLOAT16 ||
                    wuDesc->GetDataType() != ge::DT_FLOAT16,
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 only supports DT_FLOAT16 activations/weights."),
                return ge::GRAPH_FAILED);

    // Optional inputs must be addressed by IR index: GetInputDesc() uses the packed runtime index, which
    // shifts once an earlier optional input (w_gate) is absent, and then returns nullptr.
    if (hasWGate) {
        const auto* gateShape = context->GetOptionalInputShape(INPUT_W_GATE);
        const auto* gateDesc = context->GetOptionalInputDesc(INPUT_W_GATE);
        OP_CHECK_IF(gateShape == nullptr || gateDesc == nullptr || gateDesc->GetDataType() != ge::DT_FLOAT16 ||
                        gateShape->GetStorageShape().GetDimNum() != HC_WEIGHT_RANK ||
                        gateShape->GetStorageShape().GetDim(0) != static_cast<int64_t>(C) ||
                        gateShape->GetStorageShape().GetDim(1) != static_cast<int64_t>(D),
                    OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 invalid w_gate shape or dtype."),
                    return ge::GRAPH_FAILED);
    }

    uint32_t hasGamma = 0u;
    const auto* gammaShape = context->GetOptionalInputShape(INPUT_GAMMA);
    if (gammaShape != nullptr) {
        const auto* gammaDesc = context->GetOptionalInputDesc(INPUT_GAMMA);
        OP_CHECK_IF(gammaDesc == nullptr || gammaDesc->GetDataType() != ge::DT_FLOAT ||
                        gammaShape->GetStorageShape().GetDimNum() != 1 ||
                        gammaShape->GetStorageShape().GetShapeSize() != static_cast<int64_t>(D),
                    OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 invalid gamma shape or dtype."),
                    return ge::GRAPH_FAILED);
        hasGamma = 1u;
    }

    auto* rawTilingData = context->GetRawTilingData();
    OP_CHECK_IF(rawTilingData == nullptr ||
                    rawTilingData->GetCapacity() < sizeof(TextGatedResidualArch20TilingData),
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 raw tiling buffer capacity too small."),
                return ge::GRAPH_FAILED);

    const uint32_t hTile = HcArch20Common::HC20_H_TILE_PATH_A;
    const uint32_t kChunk = HcArch20Common::HC20_K_CHUNK_MAX;
    const uint32_t useCombine = hasWGate ? 1u : 0u;

    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const uint32_t usedCoreNum =
        (aicNum > 0u) ? std::min<uint32_t>(aicNum, HcArch20Common::HC20_MAX_CORES) : HcArch20Common::HC20_MAX_CORES;
    if (weightLayout == HC_WEIGHT_LAYOUT_PACKED_DOWN_UP) {
        OP_CHECK_IF(C != HC_PACKED_C || H != HC_PACKED_H || D != HC_PACKED_D || R != HC_PACKED_R,
                    OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                           "weight_layout=1 requires exact Qwen4 geometry "
                                           "C=4,H=2048,D=8192,R=256; got C=%u,H=%u,D=%u,R=%u.",
                                           C, H, D, R),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(usedCoreNum != HcArch20Common::HC20_MAX_CORES,
                    OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                           "weight_layout=1 requires %u AIC cores (Path B N-split); got %u.",
                                           HcArch20Common::HC20_MAX_CORES, usedCoreNum),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(!HcArch20Common::IsPathBEligible(usedCoreNum, C, H, R),
                    OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                           "weight_layout=1 requires the Path B N-split weight staging geometry."),
                    return ge::GRAPH_FAILED);
    }

    if (B == 0 || S == 0) {
        TextGatedResidualArch20TilingData emptyTiling{};
        emptyTiling.M = 0u;
        emptyTiling.D = D;
        emptyTiling.R = R;
        emptyTiling.H = H;
        emptyTiling.C = C;
        emptyTiling.usedCoreNum = 1u;
        emptyTiling.mTile = HcArch20Common::HC20_M_TILE_PATH_A;
        emptyTiling.hTile = hTile;
        emptyTiling.kChunk = kChunk;
        emptyTiling.useCombine = useCombine;
        emptyTiling.hasGamma = hasGamma;
        emptyTiling.pathMode = HcArch20Common::HC20_PATH_A_MSPLIT;
        emptyTiling.reserved0 = static_cast<uint32_t>(weightLayout);
        emptyTiling.eps = eps;
        std::memcpy(rawTilingData->GetData(), &emptyTiling, sizeof(emptyTiling));
        rawTilingData->SetDataSize(sizeof(emptyTiling));
        context->SetBlockDim(1);
        context->SetScheduleMode(1);
        context->SetTilingKey(0);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }

    const bool usePathB = HcArch20Common::IsPathBEligible(usedCoreNum, C, H, R);
    const uint32_t pathMode = usePathB ? HcArch20Common::HC20_PATH_B_NSPLIT : HcArch20Common::HC20_PATH_A_MSPLIT;
    const bool halfV2Shape =
        (pathMode == HcArch20Common::HC20_PATH_B_NSPLIT) && (M >= HC_HALF_V2_MIN_M) && (C == HC_HALF_V2_C) &&
        (H == HC_HALF_V2_H) && (D == HC_HALF_V2_D) && (R == HC_HALF_V2_R);
    const uint64_t arch20TilingKey = halfV2Shape ? 1ULL : 0ULL;
    const uint32_t mTile = usePathB ? HcArch20Common::SelectPathBMTile(M) : HcArch20Common::HC20_M_TILE_PATH_A;
    OP_CHECK_IF(weightLayout == HC_WEIGHT_LAYOUT_PACKED_DOWN_UP &&
                    (pathMode != HcArch20Common::HC20_PATH_B_NSPLIT || hTile != 128u || kChunk != 1024u),
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                       "weight_layout=1 requires Path B (hTile=128, kChunk=1024)."),
                return ge::GRAPH_FAILED);

    TgrArch20TilingKey cacheKey{};
    cacheKey.B = B;
    cacheKey.S = S;
    cacheKey.M = M;
    cacheKey.D = D;
    cacheKey.R = R;
    cacheKey.H = H;
    cacheKey.C = C;
    cacheKey.useCombine = useCombine;
    cacheKey.hasGamma = hasGamma;
    cacheKey.needBackward = needBackward;
    cacheKey.aicNum = aicNum;
    std::memcpy(&cacheKey.epsBits, &eps, sizeof(uint32_t));
    cacheKey.weightLayout = weightLayout;
    if (TgrArch20TilingCacheEntry* cached = TgrFindArch20TilingCache(cacheKey)) {
        TextGatedResidualArch20TilingData arch20 = cached->tiling;
        if (arch20.pathMode == HcArch20Common::HC20_PATH_B_NSPLIT) {
            uint64_t barrierAddr = 0ULL;
            uint32_t barrierSlot = 0U;
            OP_CHECK_IF(!TgrEnsureBarrierSlot(barrierAddr, barrierSlot),
                        OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                               "DAV_2002 persistent barrier allocation failed."),
                        return ge::GRAPH_FAILED);
            arch20.barrierBufAddr = barrierAddr;
            arch20.barrierSlot = barrierSlot;
        }
        std::memcpy(rawTilingData->GetData(), &arch20, sizeof(arch20));
        rawTilingData->SetDataSize(sizeof(arch20));
        context->SetBlockDim(cached->usedCoreNum);
        context->SetScheduleMode(1);
        context->SetTilingKey(arch20TilingKey);
        context->GetWorkspaceSizes(1)[0] = static_cast<size_t>(cached->workspaceBytes);
        return ge::GRAPH_SUCCESS;
    }

    matmul_tiling::MatmulApiTiling mm(ascendcPlatform);
    mm.SetAType(matmul_tiling::TPosition::TSCM, matmul_tiling::CubeFormat::NZ,
                matmul_tiling::DataType::DT_FLOAT16, false);
    mm.SetBType(matmul_tiling::TPosition::TSCM, matmul_tiling::CubeFormat::NZ,
                matmul_tiling::DataType::DT_FLOAT16, true);
    mm.SetCType(matmul_tiling::TPosition::VECIN, matmul_tiling::CubeFormat::NZ,
                matmul_tiling::DataType::DT_FLOAT);
    mm.SetOrgShape(static_cast<int32_t>(mTile), static_cast<int32_t>(HcArch20Common::HC20_BASE_N),
                   static_cast<int32_t>(kChunk));
    mm.SetShape(static_cast<int32_t>(mTile), static_cast<int32_t>(HcArch20Common::HC20_BASE_N),
                static_cast<int32_t>(kChunk));
    mm.EnableBias(false);
    mm.SetFixSplit(static_cast<int32_t>(mTile), static_cast<int32_t>(HcArch20Common::HC20_BASE_N),
                   static_cast<int32_t>(HcArch20Common::HC20_BASE_K));
    mm.SetBufferSpace(-1, -1, -1);

    AscendC::tiling::TCubeTiling rawMmTiling{};
    OP_CHECK_IF(mm.GetTiling(rawMmTiling) != 0,
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 MatmulApiTiling::GetTiling failed."),
                return ge::GRAPH_FAILED);

    // Mandatory manual override on CANN 9.1.0 dav-m200: SetFixSplit does not produce baseK=64 (E4).
    const int32_t expectedStepK = static_cast<int32_t>(kChunk / HcArch20Common::HC20_BASE_K);
    rawMmTiling.baseM = static_cast<int32_t>(mTile);
    rawMmTiling.baseN = static_cast<int32_t>(HcArch20Common::HC20_BASE_N);
    rawMmTiling.baseK = static_cast<int32_t>(HcArch20Common::HC20_BASE_K);
    rawMmTiling.stepM = 1;
    rawMmTiling.stepN = 1;
    rawMmTiling.stepKa = expectedStepK;
    rawMmTiling.stepKb = expectedStepK;
    rawMmTiling.depthA1 = expectedStepK;
    rawMmTiling.depthB1 = expectedStepK;

    OP_CHECK_IF(rawMmTiling.usedCoreNum != 1 ||
                    rawMmTiling.singleCoreM != static_cast<int32_t>(mTile) ||
                    rawMmTiling.singleCoreN != static_cast<int32_t>(HcArch20Common::HC20_BASE_N) ||
                    rawMmTiling.singleCoreK != static_cast<int32_t>(kChunk) ||
                    rawMmTiling.baseM != static_cast<int32_t>(mTile) ||
                    rawMmTiling.baseN != static_cast<int32_t>(HcArch20Common::HC20_BASE_N) ||
                    rawMmTiling.baseK != static_cast<int32_t>(HcArch20Common::HC20_BASE_K) ||
                    rawMmTiling.stepKa != expectedStepK ||
                    rawMmTiling.stepKb != expectedStepK,
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                       "Unexpected DAV_2002 TCubeTiling fields after manual override."),
                return ge::GRAPH_FAILED);

    TextGatedResidualArch20TilingData arch20{};
    if (pathMode == HcArch20Common::HC20_PATH_B_NSPLIT) {
        uint64_t barrierAddr = 0ULL;
        uint32_t barrierSlot = 0U;
        OP_CHECK_IF(!TgrEnsureBarrierSlot(barrierAddr, barrierSlot),
                    OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                           "DAV_2002 persistent barrier allocation failed."),
                    return ge::GRAPH_FAILED);
        arch20.barrierBufAddr = barrierAddr;
        arch20.barrierSlot = barrierSlot;
    }
    arch20.M = M;
    arch20.D = D;
    arch20.R = R;
    arch20.H = H;
    arch20.C = C;
    arch20.usedCoreNum = usedCoreNum;
    arch20.mTile = mTile;
    arch20.hTile = hTile;
    arch20.kChunk = kChunk;
    arch20.useCombine = useCombine;
    arch20.hasGamma = hasGamma;
    arch20.pathMode = pathMode;
    // reserved0 carries the explicit weight-layout marker (0=standard ND, 1=prepacked down/up).
    arch20.reserved0 = static_cast<uint32_t>(weightLayout);
    arch20.eps = eps;
    std::memcpy(arch20.mmTiling, &rawMmTiling, sizeof(rawMmTiling));

    std::memcpy(rawTilingData->GetData(), &arch20, sizeof(arch20));
    rawTilingData->SetDataSize(sizeof(arch20));

    const uint64_t userWs = usePathB
        ? HcArch20Common::TotalPathBWorkspaceBytes(M, mTile, D, R, useCombine)
        : HcArch20Common::TotalPathAWorkspaceBytes(usedCoreNum, mTile, D, R);
    const uint64_t libWs = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_CHECK_IF(libWs != HcArch20Common::HC20_RESERVED_WS_BYTES,
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                       "DAV_2002 GetLibApiWorkSpaceSize (%llu) != RESERVED_WORKSPACE (2 MB).",
                                       static_cast<unsigned long long>(libWs)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(userWs > std::numeric_limits<size_t>::max() - libWs,
                OP_LOGE_WITHOUT_REPORT("TextGatedResidual", "DAV_2002 workspace size overflow."),
                return ge::GRAPH_FAILED);

    context->SetBlockDim(usedCoreNum);
    context->SetScheduleMode(1);
    context->SetTilingKey(arch20TilingKey);
    context->GetWorkspaceSizes(1)[0] = static_cast<size_t>(libWs + userWs);

    TgrArch20TilingCacheEntry* cacheEntry = TgrStoreArch20TilingCache(cacheKey);
    cacheEntry->tiling = arch20;
    cacheEntry->usedCoreNum = usedCoreNum;
    cacheEntry->workspaceBytes = libWs + userWs;
    return ge::GRAPH_SUCCESS;
}

} // namespace

bool XDtypeOk(ge::DataType dt)
{
    return dt == ge::DT_FLOAT16 || dt == ge::DT_BF16;
}

ge::graphStatus Tiling4TextGatedResidual(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr)
        return ge::GRAPH_FAILED;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const NpuArch curArch = ascendcPlatform.GetCurNpuArch();
    const bool isDav2201 = curArch == NpuArch::DAV_2201;
    const auto xShapePtr = context->GetInputShape(INPUT_X);
    const auto wDownShapePtr = context->GetInputShape(INPUT_W_DOWN);
    const auto wUpShapePtr = context->GetInputShape(INPUT_W_UP);
    const auto attrs = context->GetAttrs();
    if (xShapePtr == nullptr || wDownShapePtr == nullptr || wUpShapePtr == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = xShapePtr->GetStorageShape();
    if (xShape.GetDimNum() != HC_ACTIVATION_RANK) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* channelsPtr = attrs->GetAttrPointer<int64_t>(ATTR_CHANNELS);
    const float* epsPtr = attrs->GetAttrPointer<float>(ATTR_EPS);
    const bool hasWGate = context->GetOptionalInputShape(INPUT_W_GATE) != nullptr;
    const bool* needBackwardPtr = attrs->GetAttrPointer<bool>(ATTR_NEED_BACKWARD);
    const uint32_t needBackward = (needBackwardPtr != nullptr && *needBackwardPtr) ? 1u : 0u;
    const int64_t* weightLayoutPtr =
        (attrs->GetAttrNum() > ATTR_WEIGHT_LAYOUT) ? attrs->GetAttrPointer<int64_t>(ATTR_WEIGHT_LAYOUT) : nullptr;
    const int64_t weightLayout = (weightLayoutPtr != nullptr) ? *weightLayoutPtr : HC_WEIGHT_LAYOUT_STANDARD;
    if (weightLayout != HC_WEIGHT_LAYOUT_STANDARD && weightLayout != HC_WEIGHT_LAYOUT_PACKED_DOWN_UP) {
        OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                               "weight_layout must be 0 (standard ND) or 1 (prepacked down/up), got %lld.",
                               static_cast<long long>(weightLayout));
        return ge::GRAPH_FAILED;
    }
    if (channelsPtr == nullptr || *channelsPtr <= 0) {
        return ge::GRAPH_FAILED;
    }

    const auto& wdShape = wDownShapePtr->GetStorageShape();
    const auto& wuShape = wUpShapePtr->GetStorageShape();
    if (wdShape.GetDimNum() != HC_WEIGHT_RANK || wuShape.GetDimNum() != HC_WEIGHT_RANK || epsPtr == nullptr ||
        !std::isfinite(*epsPtr) || *epsPtr < 0.f)
        return ge::GRAPH_FAILED;
    const int64_t b64 = xShape.GetDim(0), s64 = xShape.GetDim(1), d64 = xShape.GetDim(HC_FEATURE_DIM),
                  r64 = wdShape.GetDim(0);
    if (b64 < 0 || s64 < 0 || d64 <= 0 || r64 <= 0 || b64 > UINT32_MAX || s64 > UINT32_MAX || d64 > UINT32_MAX ||
        r64 > UINT32_MAX || *channelsPtr > UINT32_MAX || (s64 != 0 && b64 > UINT32_MAX / s64) ||
        wdShape.GetDim(1) != d64 || wuShape.GetDim(0) != d64 || wuShape.GetDim(1) != r64)
        return ge::GRAPH_FAILED;
    int64_t tensorBytes = 0;
    if (!AddProduct(tensorBytes, {b64, s64, d64, 4}) || !AddProduct(tensorBytes, {b64, s64, r64, 4}) ||
        !AddProduct(tensorBytes, {r64, d64, 2}) || !AddProduct(tensorBytes, {*channelsPtr, d64, 2})) {
        return ge::GRAPH_FAILED;
    }
    const int64_t B = b64;
    const int64_t S = s64;
    const uint32_t D = static_cast<uint32_t>(xShape.GetDim(HC_FEATURE_DIM));
    const uint32_t C = static_cast<uint32_t>(*channelsPtr);
    if (C == 0 || D % C != 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t H = D / C;
    const uint32_t R = static_cast<uint32_t>(wDownShapePtr->GetStorageShape().GetDim(0));
    const uint32_t M = static_cast<uint32_t>(B * S);
    {
        if (curArch == NpuArch::DAV_2002) {
            return Tiling4TextGatedResidualDav2002(context, ascendcPlatform, B, S, M, D, R, H, C,
                                                  hasWGate, needBackward, *epsPtr, weightLayout);
        }
        if (weightLayout != HC_WEIGHT_LAYOUT_STANDARD) {
            OP_LOGE_WITHOUT_REPORT("TextGatedResidual",
                                   "weight_layout=1 is only supported on Ascend310P (DAV_2002).");
            return ge::GRAPH_FAILED;
        }
    }
    if (isDav2201) {
        if (epsPtr == nullptr || *epsPtr < 0.f || D == 0 || R == 0) {
            return ge::GRAPH_FAILED;
        }
        const auto xDescEarly = context->GetInputDesc(INPUT_X);
        const auto downDesc = context->GetInputDesc(INPUT_W_DOWN);
        const auto upDesc = context->GetInputDesc(INPUT_W_UP);
        if (xDescEarly == nullptr || downDesc == nullptr || upDesc == nullptr || !XDtypeOk(xDescEarly->GetDataType()) ||
            downDesc->GetDataType() != xDescEarly->GetDataType() ||
            upDesc->GetDataType() != xDescEarly->GetDataType()) {
            return ge::GRAPH_FAILED;
        }
        const auto& wDownShape = wDownShapePtr->GetStorageShape();
        const auto& wUpShape = wUpShapePtr->GetStorageShape();
        if (wDownShape.GetDimNum() != HC_WEIGHT_RANK || wUpShape.GetDimNum() != HC_WEIGHT_RANK ||
            wDownShape.GetDim(1) != static_cast<int64_t>(D) || wUpShape.GetDim(0) != static_cast<int64_t>(D) ||
            wUpShape.GetDim(1) != static_cast<int64_t>(R)) {
            return ge::GRAPH_FAILED;
        }
        const bool useCombineNow = hasWGate;
        if (useCombineNow) {
            const auto wGateShapePtr = context->GetOptionalInputShape(INPUT_W_GATE);
            if (wGateShapePtr == nullptr || wGateShapePtr->GetStorageShape().GetDimNum() != HC_WEIGHT_RANK ||
                wGateShapePtr->GetStorageShape().GetDim(0) != static_cast<int64_t>(C) ||
                wGateShapePtr->GetStorageShape().GetDim(1) != static_cast<int64_t>(D)) {
                return ge::GRAPH_FAILED;
            }
            const auto gateDesc = context->GetInputDesc(INPUT_W_GATE);
            if (gateDesc == nullptr || gateDesc->GetDataType() != xDescEarly->GetDataType()) {
                return ge::GRAPH_FAILED;
            }
        }
        if (B == 0 || S == 0) {
            TextGatedResidualTilingData tiling;
            tiling.set_B(B);
            tiling.set_S(S);
            tiling.set_M(0);
            tiling.set_D(D);
            tiling.set_R(R);
            tiling.set_H(H);
            tiling.set_C(C);
            tiling.set_tilingKey(0);
            tiling.set_eps(epsPtr != nullptr ? *epsPtr : 0.f);
            tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
            context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
            context->SetBlockDim(1);
            context->SetTilingKey(0);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
    }
    const auto xDesc = context->GetInputDesc(INPUT_X);
    if (xDesc == nullptr || !XDtypeOk(xDesc->GetDataType())) {
        return ge::GRAPH_FAILED;
    }
    const auto* wdDesc = context->GetInputDesc(INPUT_W_DOWN);
    const auto* wuDesc = context->GetInputDesc(INPUT_W_UP);
    if (wdDesc == nullptr || wuDesc == nullptr || wdDesc->GetDataType() != xDesc->GetDataType() ||
        wuDesc->GetDataType() != xDesc->GetDataType())
        return ge::GRAPH_FAILED;
    if (hasWGate) {
        const auto* gateShape = context->GetOptionalInputShape(INPUT_W_GATE);
        const auto* gateDesc = context->GetInputDesc(INPUT_W_GATE);
        if (gateShape == nullptr || gateDesc == nullptr || gateDesc->GetDataType() != xDesc->GetDataType() ||
            gateShape->GetStorageShape().GetDimNum() != HC_WEIGHT_RANK || gateShape->GetStorageShape().GetDim(0) != C ||
            gateShape->GetStorageShape().GetDim(1) != D)
            return ge::GRAPH_FAILED;
    }
    uint32_t dtypeId = 1;
    uint32_t szT = 2;
    if (xDesc->GetDataType() == ge::DT_BF16) {
        dtypeId = HC_DTYPE_BF16;
    }
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const bool a2FullBModel = isDav2201 && aicNum >= 16u && D == 10240u && R == 320u && C == 4u && H == 2560u;
    const bool a2TunedModel = a2FullBModel && dtypeId == HC_DTYPE_BF16 && hasWGate;
    const bool a5TunedModel = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510 && aicNum >= 16u &&
                              dtypeId == HC_DTYPE_BF16 && D == 10240u && R == 320u && C == 4u && H == 2560u;
    uint32_t smallThresh = isDav2201 ? SMALL_M_THRESH_A2 : SMALL_M_THRESH;
    if (a2TunedModel) {
        smallThresh = A2_MODEL_SMALL_M_MAX + 1u;
    }
    if (a5TunedModel) {
        const uint32_t maxModelSmallM = hasWGate ? (needBackward == 0u ? 1216u : 1152u) : 1280u;
        smallThresh = maxModelSmallM + 1u;
    }
    const uint32_t smallN = (M < smallThresh) ? 1u : 0u;
    uint32_t mTask = smallN ? M_TASK_SMALL : M_TASK_LARGE;
    if (smallN != 0u) {
        if (isDav2201) {
            // M>=128 时拆成两段等长任务，行数上取整到 32。M=128/192/320/384 比固定
            // 128 或 256 快 7–13µs；M 更小时半段不足 64 行，单段更快。
            if (M >= 128u) {
                uint32_t half = M / 2u + M % 2u;
                mTask = (half + 31u) & ~31u;
            } else if (M >= 64u) {
                mTask = M_TASK_LARGE;
            }
        }
    }
    const uint32_t fullBMaxM = a2TunedModel ? A2_MODEL_FULL_B_M_MAX : (needBackward == 0u ? 512u : 256u);
    const bool a2FullB = a2FullBModel && M >= 1u && M <= fullBMaxM;
    if (a2FullB)
        mTask = M > 128u ? 128u : 64u;

    // 大路径 128 行任务不足以覆盖 AIC 时，降到 64 行提高并行度。
    if (smallN == 0u && (M / mTask + (M % mTask != 0u)) < aicNum) {
        mTask = 64u;
    }
    // A5 large kernels keep compile-time L1M=128 for C0 slot addressing even
    // when the task has only 64 valid rows. Host workspace must use that stride.
    const uint32_t l1M = smallN ? L1_M_SMALL : (isDav2201 ? mTask : M_TASK_LARGE);
    const uint32_t l1N0Small = isDav2201 ? 64u : 32u;
    const uint32_t l1N0 = smallN ? l1N0Small : (isDav2201 ? L1_N0_LARGE_A2 : L1_N0_LARGE);
    const uint32_t taskNum = M / mTask + (M % mTask != 0u);
    const uint32_t c1Swizzle = (M < D) ? 1u : 0u;
    const uint32_t useCombine = (hasWGate) ? 1u : 0u;
    // Padding and concatenation remain uint32 tile counts; reject before narrowing or alignment.
    const int64_t paddedR = (static_cast<int64_t>(R) + 31) / 32 * 32;
    const int64_t paddedC = useCombine ? (static_cast<int64_t>(C) + 31) / 32 * 32 : 0;
    const int64_t concat = static_cast<int64_t>(R) + (useCombine ? C : 0u);
    if (paddedR > UINT32_MAX || paddedC > UINT32_MAX || paddedR + paddedC > UINT32_MAX ||
        concat > static_cast<int64_t>(UINT32_MAX) - HC_WORKSPACE_ALIGN_PADDING) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t nWsGate = isDav2201 ? 0u : HcNWsGate(C, useCombine);
    const uint32_t nConcat = isDav2201 ? HcNConcat(R, C, useCombine) : HcNWsDown(R) + nWsGate;
    const uint32_t nWs = isDav2201 ? HcNWs(nConcat) : HcNWsDown(R);

    uint32_t splitkFactor = 1;
    uint32_t usedAic = 1;
    if (smallN && isDav2201) {
        const uint32_t nSliceC0 = nConcat / l1N0 + (nConcat % l1N0 != 0u);
        const uint32_t nSliceC1 = (D + L1_N1 - 1) / L1_N1;
        splitkFactor = HcGetSplitkFactor(mTask, R, D, l1M, l1N0, HcC0L1K(szT), aicNum);
        // C0 每个 wave 的循环数是 mTile×nTile；A2 bf16 的 kernel 侧 L1M0=32。
        // 不计入 mTile 会把 usedAic 压到 nSliceC1=10，C0 峰值被抬到 3 块/核。
        const uint32_t c0TileM = isDav2201 ? 32u : l1M;
        uint32_t c0Loops = nSliceC0 * splitkFactor;
        if (isDav2201) {
            c0Loops *= (mTask + c0TileM - 1u) / c0TileM;
        }
        uint32_t nSliceMax = c0Loops > nSliceC1 ? c0Loops : nSliceC1;
        usedAic = aicNum < nSliceMax ? aicNum : nSliceMax;
    } else if (smallN == 0u) {
        usedAic = aicNum < taskNum ? aicNum : taskNum;
    }
    if (a2FullB) {
        usedAic = aicNum;
        splitkFactor = 10u;
    }
    if (usedAic == 0) {
        usedAic = 1;
    }

    const auto gammaTensor = context->GetOptionalInputTensor(INPUT_GAMMA);
    uint32_t hasGamma = 0u;
    if (gammaTensor != nullptr) {
        const auto gammaShape = context->GetOptionalInputShape(INPUT_GAMMA);
        if (gammaShape == nullptr || gammaShape->GetStorageShape().GetDimNum() != 1 ||
            gammaShape->GetStorageShape().GetShapeSize() != static_cast<int64_t>(D)) {
            return ge::GRAPH_FAILED;
        }
        hasGamma = 1u;
    }
    uint32_t tilingKey = c1Swizzle | (smallN << 1); // bit0 swizzle，bit1 smallN；dtype 由 DTYPE_X

    const bool fusedSmall = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510 && smallN != 0u && C >= 2u &&
                            C <= 10u && H >= 256u && H <= 4096u && H % 256u == 0u && R >= 64u && R <= 896u &&
                            R % 64u == 0u && aicNum > 0u;
    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510 && M > 0u && smallN != 0u && !fusedSmall) {
        return ge::GRAPH_FAILED;
    }
    if (fusedSmall) {
        mTask = M;
        usedAic = aicNum;
        splitkFactor = 14u;
    }

    const bool a1b4SmallModel =
        fusedSmall && aicNum >= 16u && usedAic >= 16u &&
        (M >= 1u && (M <= 512u || (!useCombine && xDesc->GetDataType() == ge::DT_BF16 && M < SMALL_M_THRESH))) &&
        D == 10240u && R == 320u && C == 4u && H == 2560u && needBackward == 0u;
    if (a1b4SmallModel) {
        tilingKey = M > 128u ? 7u : (M > 64u ? 6u : 4u);
    }

    if (isDav2201 && smallN == 0u && useCombine && R > 0u && R % 16u == 0u && C > 0u && C <= 16u &&
        R <= 512u - HcAlignUp(C, 16u)) {
        tilingKey = 8u + c1Swizzle;
    }
    if (a2FullB)
        tilingKey = M > 128u ? 7u : (M > 64u ? 6u : 4u);

    // A5 merged C0: one 128-row FP32 accumulator and two BF16 L0B slots.
    // Down and gate start at aligned column boundaries; unsupported shapes keep keys 0/1.
    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510 && smallN == 0u && useCombine && R > 0u && R % 16u == 0u &&
        C > 0u && C <= 16u && R <= 512u - HcAlignUp(C, 16u)) {
        tilingKey = 8u + c1Swizzle;
    }
    if (M < usedAic) {
        if (tilingKey == 4u && isDav2201) {
            tilingKey = 14u;
        }
    }
    if (a2FullB && needBackward != 0u) {
        tilingKey = tilingKey == 14u ? 21u : (tilingKey == 4u ? 20u : tilingKey + 11u);
    }
    if (fusedSmall && needBackward != 0u && xDesc->GetDataType() == ge::DT_BF16 && M >= 1u && M <= 128u && C == 4u &&
        H == 2560u && R == 320u && usedAic >= 16u) {
        tilingKey = M > 64u ? 17u : (M < usedAic ? 21u : 20u);
    }
    if (a1b4SmallModel && M <= 64u) {
        const uint32_t reserve = useCombine && usedAic >= 24u ? usedAic / 4u : 0u;
        const uint32_t split = (usedAic - reserve) / 4u;
        if (split >= 4u) {
            tilingKey = M < usedAic ? 14u : 4u;
            splitkFactor = split;
        }
    }

    TextGatedResidualTilingData tiling;
    tiling.set_B(B);
    tiling.set_S(S);
    tiling.set_M(M);
    tiling.set_D(D);
    tiling.set_R(R);
    tiling.set_H(H);
    tiling.set_C(C);
    tiling.set_usedAic(usedAic);
    tiling.set_mTask(mTask);
    tiling.set_taskNum(fusedSmall ? 1u : taskNum);
    tiling.set_L1M0(l1M);
    tiling.set_L1N0(l1N0);
    tiling.set_L1M1(l1M);
    tiling.set_L1N1(L1_N1);
    tiling.set_szT(szT);
    tiling.set_useCombine(useCombine);
    tiling.set_hasGamma(hasGamma);
    tiling.set_tilingKey(HcEncodeTilingKey(dtypeId, useCombine, hasGamma, c1Swizzle, smallN));
    tiling.set_eps(epsPtr != nullptr ? *epsPtr : 1e-6f);
    tiling.set_smallN(smallN);
    tiling.set_splitkFactor(smallN ? splitkFactor : 1u);
    tiling.set_nConcat(nConcat);
    tiling.set_nWs(nWs);
    tiling.set_nWsGate(nWsGate);
    tiling.set_needBackward(needBackward);
    tiling.set_pad0(0);
    tiling.set_pad1(0u);
    tiling.set_pad2(0);
    tiling.set_pad3(0u);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    HcForwardMulSumTilingData ws{};
    ws.M = M;
    ws.D = D;
    ws.R = R;
    ws.usedAic = usedAic;
    ws.mTask = mTask;
    ws.L1M0 = l1M;
    ws.L1N0 = l1N0;
    ws.L1M1 = l1M;
    ws.L1N1 = L1_N1;
    ws.szT = szT;
    ws.smallN = smallN;
    ws.splitkFactor = smallN ? splitkFactor : 1u;
    ws.C = C;
    ws.useCombine = useCombine;
    ws.nConcat = nConcat;
    ws.nWs = nWs;
    ws.nWsGate = nWsGate;
    ws.needBackward = needBackward;

    context->SetBlockDim(usedAic);
    context->SetTilingKey(tilingKey);
    int64_t workspaceBytes = 0;
    if (!CheckedWorkspaceBytes(ws, isDav2201, fusedSmall, workspaceBytes)) {
        return ge::GRAPH_FAILED;
    }
    const auto libBytes = ascendcPlatform.GetLibApiWorkSpaceSize();
    if (libBytes > static_cast<uint64_t>(INT64_MAX) || !AddProduct(workspaceBytes, {static_cast<int64_t>(libBytes)}) ||
        static_cast<uint64_t>(workspaceBytes) > std::numeric_limits<size_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    context->GetWorkspaceSizes(1)[0] = static_cast<size_t>(workspaceBytes);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4TextGatedResidual(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(TextGatedResidual)
    .Tiling(Tiling4TextGatedResidual)
    .TilingParse<TextGatedResidualCompileInfo>(TilingPrepare4TextGatedResidual);
} // namespace optiling
