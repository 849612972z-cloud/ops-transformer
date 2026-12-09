/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lightning_indexer_v2_tiling_data.h
 * \brief Device-side mirror of the host-side LIV2TilingData layout.
 *
 * On NPU_ARCH 2002 the TBE REGISTER_TILING_DEFAULT path emits only the
 * GET_TILING_DATA macros, not the tiling struct. This header provides the packed
 * device struct. Field order/types must stay identical to the
 * TILING_DATA_FIELD_DEF* block in op_host/lightning_indexer_v2_tiling.h.
 * Guarded to 2002 so arch22/arch35 keep using the TBE-generated struct.
 */

#ifndef LIGHTNING_INDEXER_V2_TILING_DATA_H
#define LIGHTNING_INDEXER_V2_TILING_DATA_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace optiling {

// Natural alignment, NOT pack(1): the host TilingData serializer inserts a
// 4-byte placeholder before the int64 block (preTokens at offset 48, total
// 320 bytes). A pack(1) mirror would be 316 bytes and misread every field
// after maskMode. Verified by host GetDataSize()/SaveToBuffer offset probe.
struct LIV2TilingData {
    uint32_t bSize = 0;
    uint32_t n2Size = 0;
    uint32_t gSize = 0;
    uint32_t s1Size = 0;
    uint32_t s2Size = 0;
    uint32_t topk = 0;
    uint32_t maxSeqlenQ = 0;
    uint32_t usedCoreNum = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t maskMode = 0;
    int64_t preTokens = 0;
    int64_t nextTokens = 0;
    int64_t cmpRatio = 0;
    uint32_t batchSupperFlag = 0;
    uint32_t keyStride0 = 0;
    uint32_t returnValue = 0;
    int32_t candidateTopkBlocks = 0;
    uint32_t candidateBlockSize = 0;
    uint32_t batchInvariant = 0;
    uint32_t fastPathCandidate = 0;
    uint32_t s1BaseSize = 0;
    uint32_t aicNum = 0;
    uint32_t aivNum = 0;
    uint32_t physicalBlockNum = 0;
    uint32_t arch20Contract = 0;
    uint8_t mmTiling[sizeof(AscendC::tiling::TCubeTiling)] = {};
};

} // namespace optiling

#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)

#endif // LIGHTNING_INDEXER_V2_TILING_DATA_H
