/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LIGHTNING_INDEXER_V2_METADATA_ARCH20_H
#define LIGHTNING_INDEXER_V2_METADATA_ARCH20_H

#include <cstdint>

namespace optiling {

// Fixed-topology v2 is an arch20-only ABI. It deliberately shares no record
// interpretation with the arch22 Fast/normal extension.
inline constexpr uint32_t LI20FIX2_MAGIC = 0x4c493246U; // "LIF2" in the LE word stream
inline constexpr uint32_t LI20FIX2_ABI_VERSION = 2U;
inline constexpr uint32_t LI20FIX2_NPU_ARCH = 2002U;
inline constexpr uint32_t LI20FIX2_HEADER_WORDS = 64U;
inline constexpr uint32_t LI20FIX2_CORE_WORDS = 8U;
inline constexpr uint32_t LI20FIX2_BATCH_WORDS = 8U;
inline constexpr uint32_t LI20FIX2_QTILE_WORDS = 2U;
inline constexpr uint32_t LI20FIX2_MAX_BATCH = 32U;
inline constexpr uint32_t LI20FIX2_MAX_QTILES = 256U;
inline constexpr uint32_t LI20FIX2_MAX_QUERY_TOKENS = 1024U;
inline constexpr uint32_t LI20FIX2_MAX_COMPRESSED_GROUPS = 16384U;
inline constexpr uint32_t LI20FIX2_SMALL_S1 = 4U;
inline constexpr uint32_t LI20FIX2_FULL_S1 = 32U;
inline constexpr uint32_t LI20FIX2_S2_TASK = 512U;
inline constexpr uint32_t LI20FIX2_CUBE_N = 128U;
inline constexpr uint32_t LI20FIX2_TOPK = 512U;
inline constexpr uint32_t LI20FIX2_ALIGNMENT_WORDS = 1024U;
inline constexpr uint32_t LI20FIX2_PARTIAL_CORE_STRIDE_BYTES =
    LI20FIX2_SMALL_S1 * LI20FIX2_TOPK * sizeof(uint32_t);
inline constexpr uint32_t LI20FIX2_FLAGS = 0x00000007U; // fixed topology, read-only consumer, fixed four-way LD
inline constexpr uint32_t LI20FIX2_LAYOUT_ATTR = 0x14030204U; // TND/PA, mask3, cmp4, 4Q/1K, D128
inline constexpr uint32_t LI20FIX2_MATMUL_TILING_ID = 0x20024002U; // K=128, baseK=64, stepKa=stepKb=2
inline constexpr uint32_t LI20FIX2_SOURCE_EXPLICIT_CUBE = 1U; // source marker only; not a runtime enum
// Stage-6 Round 5: arch20 schedule mode carried in LIV2TilingData::arch20Contract
// (keeps sizeof(LIV2TilingData) == 320B and all field offsets unchanged).
inline constexpr uint32_t LI20FIX2_SCHEDULE_FROM_GM = 1U;          // explicit metadata tensor (v2 ABI)
inline constexpr uint32_t LI20FIX2_SCHEDULE_DEVICE_GENERATED = 2U; // metadata == nullptr: build schedule in UB per core

enum Li20Fix2HeaderField : uint32_t {
    LI20H_MAGIC = 0,
    LI20H_ABI_VERSION = 1,
    LI20H_HEADER_WORDS = 2,
    LI20H_ALIGNED_WORDS = 3,
    LI20H_NPU_ARCH = 4,
    LI20H_CORE_NUM = 5,
    LI20H_BATCH_SIZE = 6,
    LI20H_TOTAL_QUERY = 7,
    LI20H_QTILE_COUNT = 8,
    LI20H_SMALL_QCOUNT = 9,
    LI20H_FULL_QCOUNT = 10,
    LI20H_TOTAL_SMALL_TASKS = 11,
    LI20H_CORE_OFFSET = 12,
    LI20H_BATCH_OFFSET = 13,
    LI20H_QTILE_OFFSET = 14,
    LI20H_QTILE_CAPACITY = 15,
    LI20H_BATCH_CAPACITY = 16,
    LI20H_SMALL_S1 = 17,
    LI20H_FULL_S1 = 18,
    LI20H_S2_TASK = 19,
    LI20H_CUBE_N = 20,
    LI20H_TOPK = 21,
    LI20H_RETURN_VALUE = 22,
    LI20H_LAYOUT_ATTR = 23,
    LI20H_FLAGS = 24,
    LI20H_SCHEDULE_HASH = 25,
    LI20H_PARTIAL_CORE_STRIDE = 26,
    LI20H_PARTIAL_QTILE_STRIDE = 27,
    LI20H_PARTIAL_WORKSPACE_BYTES = 28,
    LI20H_BARRIER_WORDS = 29,
    LI20H_MATMUL_TILING_ID = 30,
    LI20H_SOURCE_TASK_TYPE = 31,
    LI20H_RESERVED_BEGIN = 32
};

enum Li20Fix2CoreField : uint32_t {
    LI20C_SMALL_TASK_LO = 0,
    LI20C_SMALL_TASK_HI = 1,
    LI20C_MERGE_SMALL_LO = 2,
    LI20C_MERGE_SMALL_HI = 3,
    LI20C_FULL_QCOUNT = 4,
    LI20C_FULL_COST = 5,
    LI20C_SMALL_COST = 6,
    LI20C_RESERVED = 7
};

enum Li20Fix2BatchField : uint32_t {
    LI20B_QLEN = 0,
    LI20B_SEQUSED_K = 1,
    LI20B_RESIDUAL = 2,
    LI20B_ORIGINAL_L = 3,
    LI20B_GLOBAL_ROW_BEGIN = 4,
    LI20B_QTILE_BEGIN = 5,
    LI20B_QTILE_COUNT = 6,
    LI20B_FLAGS = 7
};

#ifdef __CCE_AICORE__
#define LI20FIX2_HD __aicore__ inline constexpr
#else
#define LI20FIX2_HD inline constexpr
#endif

LI20FIX2_HD uint32_t Li20Fix2CoreOffset()
{
    return LI20FIX2_HEADER_WORDS;
}

LI20FIX2_HD uint32_t Li20Fix2BatchOffset(uint32_t coreNum)
{
    return Li20Fix2CoreOffset() + coreNum * LI20FIX2_CORE_WORDS;
}

LI20FIX2_HD uint32_t Li20Fix2QTileOffset(uint32_t coreNum)
{
    return Li20Fix2BatchOffset(coreNum) + LI20FIX2_MAX_BATCH * LI20FIX2_BATCH_WORDS;
}

LI20FIX2_HD uint32_t Li20Fix2DynamicWords(uint32_t coreNum)
{
    return Li20Fix2QTileOffset(coreNum) + LI20FIX2_MAX_QTILES * LI20FIX2_QTILE_WORDS;
}

LI20FIX2_HD uint32_t Li20Fix2AlignedWords(uint32_t coreNum)
{
    const uint32_t dynamicWords = Li20Fix2DynamicWords(coreNum);
    return (dynamicWords + LI20FIX2_ALIGNMENT_WORDS - 1U) / LI20FIX2_ALIGNMENT_WORDS *
           LI20FIX2_ALIGNMENT_WORDS;
}

LI20FIX2_HD uint32_t Li20Fix2PartialQTileStrideBytes(uint32_t coreNum)
{
    return coreNum * LI20FIX2_PARTIAL_CORE_STRIDE_BYTES;
}

LI20FIX2_HD uint32_t Li20Fix2PartialArrayBytes(uint32_t coreNum)
{
    return LI20FIX2_MAX_QTILES * Li20Fix2PartialQTileStrideBytes(coreNum);
}

LI20FIX2_HD uint32_t Li20Fix2PartialWorkspaceBytes(uint32_t coreNum)
{
    return 2U * Li20Fix2PartialArrayBytes(coreNum);
}

LI20FIX2_HD uint32_t Li20Fix2BarrierWords(uint32_t coreNum)
{
    return 8U * coreNum;
}

LI20FIX2_HD uint32_t Li20Fix2PackQTileWord0(uint32_t batchId, uint32_t qStart, uint32_t qRows,
                                                  bool full, uint32_t taskCount, uint32_t flags)
{
    return (batchId & 0x3fU) | ((qStart & 0x7ffU) << 6U) | ((qRows & 0x3fU) << 17U) |
           ((full ? 1U : 0U) << 23U) | ((taskCount & 0x3fU) << 24U) | ((flags & 0x3U) << 30U);
}

LI20FIX2_HD uint32_t Li20Fix2PackQTileWord1(uint32_t firstCore, uint32_t lastCore, bool direct,
                                                  bool partialEligible)
{
    return (firstCore & 0x3fU) | ((lastCore & 0x3fU) << 6U) | ((direct ? 1U : 0U) << 12U) |
           ((partialEligible ? 1U : 0U) << 13U);
}

LI20FIX2_HD uint32_t Li20Fix2QBatch(uint32_t word0) { return word0 & 0x3fU; }
LI20FIX2_HD uint32_t Li20Fix2QQStart(uint32_t word0) { return (word0 >> 6U) & 0x7ffU; }
LI20FIX2_HD uint32_t Li20Fix2QQRows(uint32_t word0) { return (word0 >> 17U) & 0x3fU; }
LI20FIX2_HD bool Li20Fix2QFull(uint32_t word0) { return ((word0 >> 23U) & 1U) != 0U; }
LI20FIX2_HD uint32_t Li20Fix2QTaskCount(uint32_t word0) { return (word0 >> 24U) & 0x3fU; }
LI20FIX2_HD uint32_t Li20Fix2QFlags(uint32_t word0) { return (word0 >> 30U) & 0x3U; }
LI20FIX2_HD uint32_t Li20Fix2QFirstCore(uint32_t word1) { return word1 & 0x3fU; }
LI20FIX2_HD uint32_t Li20Fix2QLastCore(uint32_t word1) { return (word1 >> 6U) & 0x3fU; }
LI20FIX2_HD bool Li20Fix2QDirect(uint32_t word1) { return ((word1 >> 12U) & 1U) != 0U; }
LI20FIX2_HD bool Li20Fix2QPartialEligible(uint32_t word1) { return ((word1 >> 13U) & 1U) != 0U; }
LI20FIX2_HD bool Li20Fix2QReservedZero(uint32_t word1) { return (word1 >> 14U) == 0U; }

#ifdef __CCE_AICORE__
#define LI20FIX2_HOST_DEVICE __aicore__ inline
#else
#define LI20FIX2_HOST_DEVICE inline
#endif

LI20FIX2_HOST_DEVICE uint32_t Li20Fix2HashWord(uint32_t hash, uint32_t value)
{
    // FNV-1a, applied to each uint32 bit pattern (not to a host-endian byte stream).
    return (hash ^ value) * 16777619U;
}

LI20FIX2_HOST_DEVICE uint32_t ComputeLi20Fix2ScheduleHash(const uint32_t* cuSeqlensQ,
                                                           const uint32_t* sequsedK,
                                                           const uint32_t* cmpResidualK,
                                                           uint32_t batchSize, uint32_t coreNum)
{
    uint32_t hash = 2166136261U;
    hash = Li20Fix2HashWord(hash, LI20FIX2_MAGIC);
    hash = Li20Fix2HashWord(hash, LI20FIX2_ABI_VERSION);
    hash = Li20Fix2HashWord(hash, coreNum);
    hash = Li20Fix2HashWord(hash, batchSize);
    hash = Li20Fix2HashWord(hash, LI20FIX2_LAYOUT_ATTR);
    for (uint32_t i = 0; i <= batchSize; ++i) {
        hash = Li20Fix2HashWord(hash, cuSeqlensQ[i]);
    }
    for (uint32_t i = 0; i < batchSize; ++i) {
        hash = Li20Fix2HashWord(hash, sequsedK[i]);
        hash = Li20Fix2HashWord(hash, cmpResidualK[i]);
    }
    return hash;
}

#undef LI20FIX2_HOST_DEVICE
#undef LI20FIX2_HD
} // namespace optiling

#endif // LIGHTNING_INDEXER_V2_METADATA_ARCH20_H
