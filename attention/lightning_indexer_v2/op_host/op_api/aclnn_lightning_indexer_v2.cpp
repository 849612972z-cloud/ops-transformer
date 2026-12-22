/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_lightning_indexer_v2.cpp
 * \brief lightning_indexer_v2 手写 aclnn 兼容接口：签名冻结为已发布的 V2 原型
 *（无 candidate 参数），candidate 能力由 aclnnLightningIndexerV3 承接。
 */

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <string.h>
#include <utility>
#include <vector>
#include "graph/types.h"
#include "acl/acl_rt.h"
#include "aclnn_lightning_indexer_v2.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

extern aclnnStatus aclnnInnerLightningIndexerV2GetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* w, const aclTensor* cuSeqlensQOptional,
    const aclTensor* cuSeqlensKOptional, const aclTensor* sequsedQOptional, const aclTensor* sequsedKOptional,
    const aclTensor* cmpResidualKOptional, const aclTensor* blockTableOptional,
    const aclTensor* outputIdxOffsetOptional, const aclTensor* metadataOptional, int64_t topk, int64_t maxSeqlenQ,
    char* layoutQ, char* layoutK, int64_t maskMode, int64_t cmpRatio, int64_t returnValue, int64_t candidateTopkBlocks,
    int64_t candidateBlockSize, const aclTensor* sparseIndices, const aclTensor* sparseValues,
    const aclTensor* candidateBlockIndicesOutOptional, const aclTensor* candidateBlockLengthOutOptional,
    uint64_t* workspaceSize, aclOpExecutor** executor);

extern aclnnStatus aclnnInnerLightningIndexerV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                const aclrtStream stream);

// candidate 关闭哨兵与缺省块大小，与 op_host/lightning_indexer_v2_tiling.h 中
// CANDIDATE_TOPK_BLOCKS_OFF 及 def 缺省值保持一致
constexpr int64_t CANDIDATE_TOPK_BLOCKS_OFF = -1;
constexpr int64_t CANDIDATE_BLOCK_SIZE_DEFAULT = 8;

// V2 原型无 candidate 出参，转发 inner 前以 (0,) int32 空 tensor 占位，
// 与 candidate 关闭时 infershape 给出的 candidate 输出形状一致
class LightningIndexerV2CandidateOutputHolder {
public:
    LightningIndexerV2CandidateOutputHolder()
    {
        std::vector<int64_t> shape = {0};
        int64_t addr = 0xff;
        candidateBlockIndices_ = aclCreateTensor(shape.data(), shape.size(), ACL_INT32, shape.data(), 0, ACL_FORMAT_ND,
                                                 shape.data(), shape.size(), static_cast<void*>(&addr));
        candidateBlockLength_ = aclCreateTensor(shape.data(), shape.size(), ACL_INT32, shape.data(), 0, ACL_FORMAT_ND,
                                                shape.data(), shape.size(), static_cast<void*>(&addr));
    }

    ~LightningIndexerV2CandidateOutputHolder()
    {
        if (candidateBlockIndices_ != nullptr) {
            aclDestroyTensor(candidateBlockIndices_);
            candidateBlockIndices_ = nullptr;
        }
        if (candidateBlockLength_ != nullptr) {
            aclDestroyTensor(candidateBlockLength_);
            candidateBlockLength_ = nullptr;
        }
    }

    const aclTensor* CandidateTopkIndices() const
    {
        return candidateBlockIndices_;
    }

    const aclTensor* CandidateBlockLength() const
    {
        return candidateBlockLength_;
    }

private:
    const aclTensor* candidateBlockIndices_ = nullptr;
    const aclTensor* candidateBlockLength_ = nullptr;
};

aclnnStatus aclnnLightningIndexerV2GetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* w, const aclTensor* cuSeqlensQOptional,
    const aclTensor* cuSeqlensKOptional, const aclTensor* sequsedQOptional, const aclTensor* sequsedKOptional,
    const aclTensor* cmpResidualKOptional, const aclTensor* blockTableOptional,
    const aclTensor* outputIdxOffsetOptional, const aclTensor* metadataOptional, int64_t topk, int64_t maxSeqlenQ,
    char* layoutQOptional, char* layoutKOptional, int64_t maskMode, int64_t cmpRatio, int64_t returnValue,
    const aclTensor* sparseIndices, const aclTensor* sparseValues, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (q == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "q pointer is null, cannot get data type!");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (k == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "k pointer is null, cannot get data type!");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (w == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "w pointer is null, cannot get data type!");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (sparseIndices == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "sparseIndices cannot be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (sparseValues == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "sparseValues cannot be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize or executor cannot be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    LightningIndexerV2CandidateOutputHolder candidateOutputHolder;
    if (candidateOutputHolder.CandidateTopkIndices() == nullptr ||
        candidateOutputHolder.CandidateBlockLength() == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Failed to create the candidate output placeholder of LightningIndexerV2!");
        return ge::GRAPH_FAILED;
    }

    // V2 兼容接口固定 candidate 关闭：转发语义与已发布版本（单级 TopK）一致
    return aclnnInnerLightningIndexerV2GetWorkspaceSize(
        q, k, w, cuSeqlensQOptional, cuSeqlensKOptional, sequsedQOptional, sequsedKOptional, cmpResidualKOptional,
        blockTableOptional, outputIdxOffsetOptional, metadataOptional, topk, maxSeqlenQ, layoutQOptional,
        layoutKOptional, maskMode, cmpRatio, returnValue, CANDIDATE_TOPK_BLOCKS_OFF, CANDIDATE_BLOCK_SIZE_DEFAULT,
        sparseIndices, sparseValues, candidateOutputHolder.CandidateTopkIndices(),
        candidateOutputHolder.CandidateBlockLength(), workspaceSize, executor);
}


// ---------------------------------------------------------------------------
// Ascend310P (dav-m200 / arch20) SoftSyncAll barrier clear helper.
//
// The arch20 kernel synchronizes its fuse cores through the software SyncAll
// GM barrier, whose per-core 32B slots (Li20Fix2BarrierWords(coreNum) =
// 8*coreNum int32 words) are monotonic generation counters: each core reads
// its own slot v, writes v+1 and polls until the sum reaches
// totalBlocks*(v+1). All participating cores must start from the same
// stale-free value (zero). The barrier is not reset at kernel exit, and a
// direct-path launch (taskCount=1) never writes it, so a reused graph/workspace
// that first runs a partial-path shape (taskCount>=2, hasPartialTiles_=true)
// can see non-uniform stale bytes across cores and deadlock (507014 aicore
// timeout). Clear only the barrier region plus the 32B tail, derived from the
// actual tiling formula
//   workspaceSize = libApiWs + 2*partialArrayBytes
//                   + Li20Fix2BarrierWords(coreNum)*sizeof(int32_t) + 32,
// never the 32 MiB partial arrays or the platform reservation prefix.
//
// Preferred clear mechanism is a D2D memcpy from a persistent 512B zero
// source (one per (deviceId, aclrtContext), lazily initialized via synchronous
// aclrtMalloc + aclrtMemset outside capture). On 310P a D2D 288B memcpy is a
// ~1us MEMCPY_ASYNC task vs ~25-36us MemcopyAsync for aclrtMemsetAsync.
// aclrtMemsetAsync remains the fallback whenever the zero source is not ready,
// the stream is capturing without an initialized source, the capture query
// fails, or alignment/size/API checks fail. Under ACLGraph capture the chosen
// D2D node (or fallback memset) is captured and executes before the kernel on
// every replay, covering first use, same-graph replay and cross-bucket reuse.
// ---------------------------------------------------------------------------
constexpr uint32_t kArch20MaxFuseCores = 32U;
constexpr uint64_t kArch20BarrierWordsPerCore = 8ULL;
constexpr uint64_t kArch20BarrierTailBytes = 32ULL;
constexpr size_t kArch20ZeroSourceBytes = 512U;
constexpr uintptr_t kArch20D2DAlignBytes = 64U;

static std::mutex& Arch20ZeroSourceMutex()
{
    static std::mutex mutex;
    return mutex;
}

static std::map<std::pair<int32_t, uintptr_t>, void*>& Arch20ZeroSourceMap()
{
    static std::map<std::pair<int32_t, uintptr_t>, void*> sources;
    return sources;
}

// The zero sources are intentionally never freed during process lifetime: a
// 512B allocation per (deviceId, aclrtContext) is negligible, and an ACLGraph
// captured with a source may replay after any context switch; freeing could
// turn a stale context into a use-after-free. Entries are keyed by
// (deviceId, aclrtContext) and never shared across devices or contexts.
static void* LookupArch20ZeroSource(int32_t deviceId, uintptr_t context)
{
    std::lock_guard<std::mutex> lock(Arch20ZeroSourceMutex());
    const auto& sources = Arch20ZeroSourceMap();
    const auto it = sources.find(std::make_pair(deviceId, context));
    return it == sources.end() ? nullptr : it->second;
}

// Call only outside stream capture (aclrtMalloc / synchronous aclrtMemset are
// not capture-safe). Returns nullptr on any failure; caller falls back to
// aclrtMemsetAsync.
static void* InitArch20ZeroSource(int32_t deviceId, uintptr_t context)
{
    std::lock_guard<std::mutex> lock(Arch20ZeroSourceMutex());
    auto& sources = Arch20ZeroSourceMap();
    const auto key = std::make_pair(deviceId, context);
    const auto it = sources.find(key);
    if (it != sources.end()) {
        return it->second;
    }
    void* ptr = nullptr;
    if (aclrtMalloc(&ptr, kArch20ZeroSourceBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || ptr == nullptr) {
        return nullptr;
    }
    if (aclrtMemset(ptr, kArch20ZeroSourceBytes, 0, kArch20ZeroSourceBytes) != ACL_SUCCESS) {
        (void)aclrtFree(ptr);
        return nullptr;
    }
    sources.emplace(key, ptr);
    return ptr;
}

static aclnnStatus ClearArch20Barrier(void* workspace, uint64_t workspaceSize, aclrtStream stream, const char* opName)
{
    const uint32_t coreNum = std::max(op::GetCurrentPlatformInfo().GetCubeCoreNum(),
                                      op::GetCurrentPlatformInfo().GetVectorCoreNum());
    if (coreNum < 1U || coreNum > kArch20MaxFuseCores) {
        OP_LOGE(ACLNN_ERR_INNER, "%s arch20 invalid fuse core count: %u.", opName, coreNum);
        return ACLNN_ERR_INNER;
    }
    const uint64_t barrierBytes = kArch20BarrierWordsPerCore * static_cast<uint64_t>(coreNum) * sizeof(int32_t);
    const uint64_t clearLen = barrierBytes + kArch20BarrierTailBytes;
    if (workspaceSize < clearLen) {
        OP_LOGE(ACLNN_ERR_INNER,
                "%s arch20 workspace too small for barrier clear: workspaceSize=%llu clearLen=%llu.", opName,
                static_cast<unsigned long long>(workspaceSize), static_cast<unsigned long long>(clearLen));
        return ACLNN_ERR_INNER;
    }
    uint8_t* const dst = static_cast<uint8_t*>(workspace) + (workspaceSize - clearLen);
    const bool dstAligned = (reinterpret_cast<uintptr_t>(dst) % kArch20D2DAlignBytes) == 0U;

    int32_t deviceId = -1;
    aclrtContext context = nullptr;
    const bool haveKey = (aclrtGetDevice(&deviceId) == ACL_SUCCESS) &&
                         (aclrtGetCurrentContext(&context) == ACL_SUCCESS) && (context != nullptr);

    // Capture detection: only initialize/use the persistent zero source outside
    // capture; inside ACTIVE capture use an already-cached source if available,
    // otherwise keep the capture-safe aclrtMemsetAsync fallback so the first
    // capture still clears the barrier (zero source initializes on the next
    // non-capture launch). Any query failure/invalidated state stays on memset.
    aclmdlRICaptureStatus captureStatus = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI modelRI = nullptr;
    void* zeroSrc = nullptr;
    if (aclmdlRICaptureGetInfo(stream, &captureStatus, &modelRI) == ACL_SUCCESS && haveKey) {
        if (captureStatus == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) {
            zeroSrc = LookupArch20ZeroSource(deviceId, reinterpret_cast<uintptr_t>(context));
        } else if (captureStatus == ACL_MODEL_RI_CAPTURE_STATUS_NONE) {
            zeroSrc = InitArch20ZeroSource(deviceId, reinterpret_cast<uintptr_t>(context));
        }
    }
    const bool canD2D = zeroSrc != nullptr && dstAligned && clearLen <= kArch20ZeroSourceBytes &&
                        (reinterpret_cast<uintptr_t>(zeroSrc) % kArch20D2DAlignBytes) == 0U;
    if (canD2D) {
        const aclError copyRet = aclrtMemcpyAsync(dst, clearLen, zeroSrc, clearLen,
                                                  ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        if (copyRet == ACL_SUCCESS) {
            return ACLNN_SUCCESS;
        }
    }
    const aclError clearRet = aclrtMemsetAsync(dst, clearLen, 0, clearLen, stream);
    if (clearRet != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "%s arch20 barrier clear failed: ret=%d.", opName,
                static_cast<int32_t>(clearRet));
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLightningIndexerV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    const aclrtStream stream)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2002 && workspace != nullptr &&
        workspaceSize != 0U) {
        const aclnnStatus clearStatus = ClearArch20Barrier(workspace, workspaceSize, stream, "LightningIndexerV2");
        if (clearStatus != ACLNN_SUCCESS) {
            return clearStatus;
        }
    }
    return aclnnInnerLightningIndexerV2(workspace, workspaceSize, executor, stream);
}

} // namespace

#ifdef __cplusplus
}
#endif
