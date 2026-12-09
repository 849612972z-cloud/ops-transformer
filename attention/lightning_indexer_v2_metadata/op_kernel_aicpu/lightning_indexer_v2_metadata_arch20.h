/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LIGHTNING_INDEXER_V2_METADATA_PRODUCER_ARCH20_H
#define LIGHTNING_INDEXER_V2_METADATA_PRODUCER_ARCH20_H

#include <cstdint>

#include "../../lightning_indexer_v2/op_kernel/lightning_indexer_v2_metadata_arch20.h"

namespace aicpu::liv2_metadata {

// Host-only input view. All pointed-to arrays use the public int32 contract;
// metadata is emitted as the uint32 bit patterns defined by Li20Fix2 ABI.
struct Li20Fix2ProducerInput {
    const int32_t* cuSeqlensQ{nullptr};
    const int32_t* sequsedK{nullptr};
    const int32_t* cmpResidualK{nullptr};
    uint32_t batchSize{0U};
    uint32_t coreNum{0U};
    uint64_t metadataCapacityWords{0U};
    int64_t numHeadsQ{0};
    int64_t numHeadsK{0};
    int64_t headDim{0};
    int64_t topk{0};
    int64_t maxSeqlenQ{0};
    int64_t maxSeqlenK{0};
    const char* layoutQ{nullptr};
    const char* layoutK{nullptr};
    int64_t maskMode{0};
    int64_t cmpRatio{0};
};

enum class Li20Fix2BuildStatus : uint32_t {
    OK = 0U,
    NULLPTR,
    CORE_COUNT,
    CAPACITY,
    BATCH,
    TOTAL_QUERY,
    CUQ,
    SEQUSED_K,
    RESIDUAL,
    ORIGINAL_LENGTH,
    ATTR,
    QTILE_OVERFLOW,
    INTERNAL
};

// Clears exactly Li20Fix2AlignedWords(coreNum) words before validating and
// publishing a schedule. The function has no CANN/NPU dependencies so the
// deterministic topology can be tested as an ordinary host C++ unit.
Li20Fix2BuildStatus BuildFixedTopology(const Li20Fix2ProducerInput& input, uint32_t* metadata);
const char* Li20Fix2BuildStatusMessage(Li20Fix2BuildStatus status);

} // namespace aicpu::liv2_metadata

#endif // LIGHTNING_INDEXER_V2_METADATA_PRODUCER_ARCH20_H
