/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lightning_indexer_v2_metadata_arch20.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

#include "../../lightning_indexer_v2/op_kernel/lightning_indexer_v2_metadata_arch20.h"

namespace aicpu::liv2_metadata {
namespace {

using namespace optiling;

struct QTileBuild {
    uint32_t batchId{0U};
    uint32_t qStart{0U};
    uint32_t rows{0U};
    uint32_t taskCount{0U};
    uint32_t firstTask{0U};
    uint32_t cost{0U};
    bool full{false};
    uint32_t firstCore{0U};
    uint32_t lastCore{0U};
};

struct CoreBuild {
    uint32_t smallTaskLo{0U};
    uint32_t smallTaskHi{0U};
    uint32_t fullQCount{0U};
    uint32_t fullCost{0U};
    uint32_t smallCost{0U};
};

inline uint32_t VisibleGroups(uint32_t originalL, uint32_t qLen, uint32_t sequsedK,
                              uint32_t qStart, uint32_t row)
{
    const int64_t originalRight = static_cast<int64_t>(originalL) - static_cast<int64_t>(qLen) +
                                  static_cast<int64_t>(qStart) + static_cast<int64_t>(row) + 1;
    if (originalRight <= 0 || sequsedK == 0U) {
        return 0U;
    }
    const uint32_t groups = static_cast<uint32_t>(originalRight / 4);
    return std::min(groups, sequsedK);
}

inline std::pair<uint32_t, uint32_t> BalancedRange(uint32_t items, uint32_t cores, uint32_t core)
{
    const uint32_t base = items / cores;
    const uint32_t remainder = items % cores;
    const uint32_t lo = core * base + std::min(core, remainder);
    return {lo, lo + base + (core < remainder ? 1U : 0U)};
}

inline uint32_t CoreForTask(const std::vector<CoreBuild>& cores, uint32_t task)
{
    for (uint32_t core = 0U; core < cores.size(); ++core) {
        if (task >= cores[core].smallTaskLo && task < cores[core].smallTaskHi) {
            return core;
        }
    }
    return 0U;
}

inline bool ProductionAttributesValid(const Li20Fix2ProducerInput& input)
{
    return input.numHeadsQ == 4 && input.numHeadsK == 1 && input.headDim == 128 && input.topk == 512 &&
           input.maxSeqlenQ == -1 && input.maxSeqlenK == -1 && input.layoutQ != nullptr &&
           input.layoutK != nullptr && std::strcmp(input.layoutQ, "TND") == 0 &&
           std::strcmp(input.layoutK, "PA_BBND") == 0 && input.maskMode == 3 && input.cmpRatio == 4;
}

} // namespace

const char* Li20Fix2BuildStatusMessage(Li20Fix2BuildStatus status)
{
    switch (status) {
        case Li20Fix2BuildStatus::OK: return "ok";
        case Li20Fix2BuildStatus::NULLPTR: return "null pointer";
        case Li20Fix2BuildStatus::CORE_COUNT: return "runtime core count must be in [1,32]";
        case Li20Fix2BuildStatus::CAPACITY: return "metadata capacity is smaller than aligned fixed-topology size";
        case Li20Fix2BuildStatus::BATCH: return "batch must be in [1,32]";
        case Li20Fix2BuildStatus::TOTAL_QUERY: return "total query tokens must be in [1,1024]";
        case Li20Fix2BuildStatus::CUQ: return "cu_seqlens_q must start at zero and be nondecreasing";
        case Li20Fix2BuildStatus::SEQUSED_K: return "seqused_k must be in [0,16384]";
        case Li20Fix2BuildStatus::RESIDUAL: return "cmp_residual_k must be in [0,4)";
        case Li20Fix2BuildStatus::ORIGINAL_LENGTH: return "original length must not exceed 65537";
        case Li20Fix2BuildStatus::ATTR: return "attributes are outside the Ascend310P production whitelist";
        case Li20Fix2BuildStatus::QTILE_OVERFLOW: return "q-tile directory exceeds fixed capacity";
        case Li20Fix2BuildStatus::INTERNAL: return "internal fixed-topology construction failure";
    }
    return "unknown fixed-topology status";
}

Li20Fix2BuildStatus BuildFixedTopology(const Li20Fix2ProducerInput& input, uint32_t* metadata)
{
    if (metadata == nullptr) {
        return Li20Fix2BuildStatus::NULLPTR;
    }
    if (input.coreNum == 0U || input.coreNum > 32U) {
        return Li20Fix2BuildStatus::CORE_COUNT;
    }
    const uint32_t alignedWords = Li20Fix2AlignedWords(input.coreNum);
    if (input.metadataCapacityWords < alignedWords) {
        return Li20Fix2BuildStatus::CAPACITY;
    }

    // Dirty replay contract: invalidate the complete aligned buffer before any
    // value-level validation or descriptor publication.
    std::fill_n(metadata, alignedWords, 0U);

    if (input.cuSeqlensQ == nullptr || input.sequsedK == nullptr || input.cmpResidualK == nullptr) {
        return Li20Fix2BuildStatus::NULLPTR;
    }
    if (!ProductionAttributesValid(input)) {
        return Li20Fix2BuildStatus::ATTR;
    }
    if (input.batchSize == 0U || input.batchSize > LI20FIX2_MAX_BATCH) {
        return Li20Fix2BuildStatus::BATCH;
    }
    if (input.cuSeqlensQ[0] != 0) {
        return Li20Fix2BuildStatus::CUQ;
    }
    for (uint32_t batch = 0U; batch < input.batchSize; ++batch) {
        if (input.cuSeqlensQ[batch] > input.cuSeqlensQ[batch + 1U]) {
            return Li20Fix2BuildStatus::CUQ;
        }
    }
    const int32_t totalQuery = input.cuSeqlensQ[input.batchSize];
    if (totalQuery < 1 || totalQuery > static_cast<int32_t>(LI20FIX2_MAX_QUERY_TOKENS)) {
        return Li20Fix2BuildStatus::TOTAL_QUERY;
    }

    std::vector<CoreBuild> cores(input.coreNum);
    std::vector<QTileBuild> qTiles;
    qTiles.reserve(static_cast<size_t>(totalQuery));
    uint32_t smallQCount = 0U;
    uint32_t fullQCount = 0U;
    uint32_t totalSmallTasks = 0U;
    const uint32_t batchOffset = Li20Fix2BatchOffset(input.coreNum);

    for (uint32_t batch = 0U; batch < input.batchSize; ++batch) {
        const int32_t seqK = input.sequsedK[batch];
        const int32_t residual = input.cmpResidualK[batch];
        if (seqK < 0 || seqK > static_cast<int32_t>(LI20FIX2_MAX_COMPRESSED_GROUPS)) {
            return Li20Fix2BuildStatus::SEQUSED_K;
        }
        if (residual < 0 || residual >= 4) {
            return Li20Fix2BuildStatus::RESIDUAL;
        }
        const uint32_t originalL = static_cast<uint32_t>(seqK) * 4U + static_cast<uint32_t>(residual);
        if (originalL > 65537U) {
            return Li20Fix2BuildStatus::ORIGINAL_LENGTH;
        }
        const uint32_t qLen = static_cast<uint32_t>(input.cuSeqlensQ[batch + 1U] - input.cuSeqlensQ[batch]);
        const uint32_t qTileBegin = static_cast<uint32_t>(qTiles.size());
        const bool fullClass = qLen > LI20FIX2_SMALL_S1;
        const uint32_t tileSize = fullClass ? LI20FIX2_FULL_S1 : LI20FIX2_SMALL_S1;
        const uint32_t batchQTileCount = qLen == 0U ? 0U : (qLen + tileSize - 1U) / tileSize;
        if (qTiles.size() + batchQTileCount > LI20FIX2_MAX_QTILES) {
            return Li20Fix2BuildStatus::QTILE_OVERFLOW;
        }

        uint32_t* batchDesc = metadata + batchOffset + batch * LI20FIX2_BATCH_WORDS;
        batchDesc[LI20B_QLEN] = qLen;
        batchDesc[LI20B_SEQUSED_K] = static_cast<uint32_t>(seqK);
        batchDesc[LI20B_RESIDUAL] = static_cast<uint32_t>(residual);
        batchDesc[LI20B_ORIGINAL_L] = originalL;
        batchDesc[LI20B_GLOBAL_ROW_BEGIN] = static_cast<uint32_t>(input.cuSeqlensQ[batch]);
        batchDesc[LI20B_QTILE_BEGIN] = qTileBegin;
        batchDesc[LI20B_QTILE_COUNT] = batchQTileCount;
        batchDesc[LI20B_FLAGS] = 0U;

        for (uint32_t qStart = 0U; qStart < qLen; qStart += tileSize) {
            QTileBuild tile;
            tile.batchId = batch;
            tile.qStart = qStart;
            tile.rows = std::min(tileSize, qLen - qStart);
            tile.full = fullClass;
            const uint32_t maxVisible = VisibleGroups(originalL, qLen, static_cast<uint32_t>(seqK),
                                                      qStart, tile.rows - 1U);
            tile.taskCount = (maxVisible + LI20FIX2_S2_TASK - 1U) / LI20FIX2_S2_TASK;
            if (tile.full) {
                ++fullQCount;
                const uint32_t halfCount = (tile.rows + 15U) / 16U;
                tile.cost = tile.taskCount * 4U * halfCount;
            } else {
                ++smallQCount;
                tile.firstTask = totalSmallTasks;
                totalSmallTasks += tile.taskCount;
                tile.cost = tile.taskCount * 4U;
            }
            qTiles.push_back(tile);
        }
    }

    // Stage-6 Round 1: when independent query rows or q-tiles already fill all
    // cores, keep each small q-tile whole on one core (query-parallel direct).
    // Splitting KV across cores there only adds GM partial round-trips, SyncAll
    // and LD merges without adding useful parallelism. With fewer than `coreNum`
    // query rows AND q-tiles (e.g. single-request long-KV decode), retain the
    // 8-core KV-split partial path.
    const bool queryParallelDirect =
        (static_cast<uint32_t>(totalQuery) >= input.coreNum) ||
        (static_cast<uint32_t>(qTiles.size()) >= input.coreNum);

    auto placeFullTiles = [&]() {
        // Small ranges are known before full placement. Full tiles remain atomic;
        // least-loaded selection accounts for both costs and ties by lowest core.
        for (QTileBuild& tile : qTiles) {
            if (!tile.full) {
                continue;
            }
            uint32_t selected = 0U;
            uint32_t selectedLoad = cores[0].fullCost + cores[0].smallCost;
            for (uint32_t core = 1U; core < input.coreNum; ++core) {
                const uint32_t load = cores[core].fullCost + cores[core].smallCost;
                if (load < selectedLoad) {
                    selected = core;
                    selectedLoad = load;
                }
            }
            tile.firstCore = selected;
            tile.lastCore = selected;
            ++cores[selected].fullQCount;
            cores[selected].fullCost += tile.cost;
        }
    };

    if (queryParallelDirect) {
        std::vector<uint32_t> smallOrder;
        smallOrder.reserve(qTiles.size());
        for (uint32_t q = 0U; q < qTiles.size(); ++q) {
            if (!qTiles[q].full) {
                smallOrder.push_back(q);
            }
        }
        // Contiguous whole-tile partition near the proportional task share.
        const uint32_t nSmall = static_cast<uint32_t>(smallOrder.size());
        uint32_t cursor = 0U;
        uint32_t taskCursor = 0U;
        for (uint32_t core = 0U; core < input.coreNum; ++core) {
            const uint32_t lo = taskCursor;
            const uint32_t remTiles = nSmall - cursor;
            const uint32_t remCores = input.coreNum - core;
            if (remTiles != 0U) {
                const uint32_t target = static_cast<uint32_t>(
                    (static_cast<uint64_t>(totalSmallTasks) * (core + 1U)) / input.coreNum);
                const uint32_t maxTake = remTiles < remCores ? 1U : (remTiles - remCores + 1U);
                const uint32_t minTake = remCores == 1U ? remTiles : (remTiles >= remCores ? 1U : 0U);
                uint32_t taken = 0U;
                uint32_t sum = 0U;
                while (taken < maxTake) {
                    const uint32_t t = qTiles[smallOrder[cursor + taken]].taskCount;
                    if (taken >= minTake) {
                        // Compare cumulative task prefixes against the cumulative
                        // target share and stop before a tile that moves us away.
                        const uint32_t current = taskCursor + sum;
                        const uint32_t next = current + t;
                        const uint32_t beforeDist = target > current ? target - current : current - target;
                        const uint32_t afterDist = target > next ? target - next : next - target;
                        if (afterDist >= beforeDist) {
                            break;
                        }
                    }
                    sum += t;
                    ++taken;
                }
                cursor += taken;
                taskCursor += sum;
            }
            cores[core].smallTaskLo = lo;
            cores[core].smallTaskHi = taskCursor;
            cores[core].smallCost = (taskCursor - lo) * 4U;
        }
        placeFullTiles();
        uint32_t core = 0U;
        for (QTileBuild& tile : qTiles) {
            if (tile.full || tile.taskCount == 0U) {
                continue;
            }
            while (core + 1U < input.coreNum && tile.firstTask >= cores[core].smallTaskHi) {
                ++core;
            }
            if (tile.firstTask < cores[core].smallTaskLo ||
                tile.firstTask + tile.taskCount > cores[core].smallTaskHi) {
                return Li20Fix2BuildStatus::INTERNAL;
            }
            tile.firstCore = core;
            tile.lastCore = core;
        }
    } else {
        for (uint32_t core = 0U; core < input.coreNum; ++core) {
            const auto range = BalancedRange(totalSmallTasks, input.coreNum, core);
            cores[core].smallTaskLo = range.first;
            cores[core].smallTaskHi = range.second;
            cores[core].smallCost = (range.second - range.first) * 4U;
        }
        placeFullTiles();
        for (QTileBuild& tile : qTiles) {
            if (tile.full || tile.taskCount == 0U) {
                continue;
            }
            tile.firstCore = CoreForTask(cores, tile.firstTask);
            tile.lastCore = CoreForTask(cores, tile.firstTask + tile.taskCount - 1U);
            if (tile.firstCore >= input.coreNum || tile.lastCore >= input.coreNum) {
                return Li20Fix2BuildStatus::INTERNAL;
            }
        }
    }

    const uint32_t coreOffset = Li20Fix2CoreOffset();
    for (uint32_t core = 0U; core < input.coreNum; ++core) {
        uint32_t* desc = metadata + coreOffset + core * LI20FIX2_CORE_WORDS;
        desc[LI20C_SMALL_TASK_LO] = cores[core].smallTaskLo;
        desc[LI20C_SMALL_TASK_HI] = cores[core].smallTaskHi;
        desc[LI20C_FULL_QCOUNT] = cores[core].fullQCount;
        desc[LI20C_FULL_COST] = cores[core].fullCost;
        desc[LI20C_SMALL_COST] = cores[core].smallCost;
    }

    const uint32_t qTileOffset = Li20Fix2QTileOffset(input.coreNum);
    std::vector<uint32_t> mergeTiles;
    mergeTiles.reserve(qTiles.size());
    for (uint32_t q = 0U; q < qTiles.size(); ++q) {
        const QTileBuild& tile = qTiles[q];
        const bool direct = tile.full || tile.taskCount == 1U ||
                            (queryParallelDirect && tile.taskCount > 1U);
        const bool partialEligible = !tile.full && !direct && tile.taskCount > 1U;
        metadata[qTileOffset + q * LI20FIX2_QTILE_WORDS] =
            Li20Fix2PackQTileWord0(tile.batchId, tile.qStart, tile.rows, tile.full, tile.taskCount, 0U);
        metadata[qTileOffset + q * LI20FIX2_QTILE_WORDS + 1U] =
            Li20Fix2PackQTileWord1(tile.firstCore, tile.lastCore, direct, partialEligible);
        if (!tile.full && !direct) {
            mergeTiles.push_back(q);
        }
    }

    // Merge ranges are global q-tile indices. Direct/full entries inside a
    // range are skipped by the consumer, so ranges stay contiguous without
    // duplicating ownership of any small tile that actually needs LD.
    for (uint32_t core = 0U; core < input.coreNum; ++core) {
        const auto range = BalancedRange(static_cast<uint32_t>(mergeTiles.size()), input.coreNum, core);
        uint32_t mergeLo = 0U;
        uint32_t mergeHi = 0U;
        if (range.first != range.second) {
            mergeLo = mergeTiles[range.first];
            mergeHi = mergeTiles[range.second - 1U] + 1U;
        }
        uint32_t* desc = metadata + coreOffset + core * LI20FIX2_CORE_WORDS;
        desc[LI20C_MERGE_SMALL_LO] = mergeLo;
        desc[LI20C_MERGE_SMALL_HI] = mergeHi;
    }

    const auto* cuQWords = reinterpret_cast<const uint32_t*>(input.cuSeqlensQ);
    const auto* seqKWords = reinterpret_cast<const uint32_t*>(input.sequsedK);
    const auto* residualWords = reinterpret_cast<const uint32_t*>(input.cmpResidualK);
    metadata[LI20H_MAGIC] = LI20FIX2_MAGIC;
    metadata[LI20H_ABI_VERSION] = LI20FIX2_ABI_VERSION;
    metadata[LI20H_HEADER_WORDS] = LI20FIX2_HEADER_WORDS;
    metadata[LI20H_ALIGNED_WORDS] = alignedWords;
    metadata[LI20H_NPU_ARCH] = LI20FIX2_NPU_ARCH;
    metadata[LI20H_CORE_NUM] = input.coreNum;
    metadata[LI20H_BATCH_SIZE] = input.batchSize;
    metadata[LI20H_TOTAL_QUERY] = static_cast<uint32_t>(totalQuery);
    metadata[LI20H_QTILE_COUNT] = static_cast<uint32_t>(qTiles.size());
    metadata[LI20H_SMALL_QCOUNT] = smallQCount;
    metadata[LI20H_FULL_QCOUNT] = fullQCount;
    metadata[LI20H_TOTAL_SMALL_TASKS] = totalSmallTasks;
    metadata[LI20H_CORE_OFFSET] = coreOffset;
    metadata[LI20H_BATCH_OFFSET] = batchOffset;
    metadata[LI20H_QTILE_OFFSET] = qTileOffset;
    metadata[LI20H_QTILE_CAPACITY] = LI20FIX2_MAX_QTILES;
    metadata[LI20H_BATCH_CAPACITY] = LI20FIX2_MAX_BATCH;
    metadata[LI20H_SMALL_S1] = LI20FIX2_SMALL_S1;
    metadata[LI20H_FULL_S1] = LI20FIX2_FULL_S1;
    metadata[LI20H_S2_TASK] = LI20FIX2_S2_TASK;
    metadata[LI20H_CUBE_N] = LI20FIX2_CUBE_N;
    metadata[LI20H_TOPK] = LI20FIX2_TOPK;
    metadata[LI20H_RETURN_VALUE] = 0U;
    metadata[LI20H_LAYOUT_ATTR] = LI20FIX2_LAYOUT_ATTR;
    metadata[LI20H_FLAGS] = LI20FIX2_FLAGS;
    metadata[LI20H_SCHEDULE_HASH] =
        ComputeLi20Fix2ScheduleHash(cuQWords, seqKWords, residualWords, input.batchSize, input.coreNum);
    metadata[LI20H_PARTIAL_CORE_STRIDE] = LI20FIX2_PARTIAL_CORE_STRIDE_BYTES;
    metadata[LI20H_PARTIAL_QTILE_STRIDE] = Li20Fix2PartialQTileStrideBytes(input.coreNum);
    metadata[LI20H_PARTIAL_WORKSPACE_BYTES] = Li20Fix2PartialWorkspaceBytes(input.coreNum);
    metadata[LI20H_BARRIER_WORDS] = Li20Fix2BarrierWords(input.coreNum);
    metadata[LI20H_MATMUL_TILING_ID] = LI20FIX2_MATMUL_TILING_ID;
    metadata[LI20H_SOURCE_TASK_TYPE] = LI20FIX2_SOURCE_EXPLICIT_CUBE;
    return Li20Fix2BuildStatus::OK;
}

} // namespace aicpu::liv2_metadata
