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
 * \file gbsa_arch20_sync.h
 * \brief Intra-core event chains and the fuse-core soft barrier used by the arch20 GBSA kernel.
 *
 * Davinci-m200 notes (errata E6/E15):
 *  - The fuse core has no AIC/AIV split, so the source CrossCore flag pairs do not exist.
 *    Every producer/consumer edge is an explicit SetFlag/WaitFlag pair plus a
 *    PipeBarrier<PIPE_ALL> at the stage boundary that crosses pipes.
 *  - A vector-only manual event chain can hang; GBSA always brackets vector work with
 *    cube (Matmul) work, so the stage barriers below are the only required fences.
 *  - `AscendC::SyncAll()` (hardware barrier) is NOT implemented on 2002; only the
 *    SoftSyncAll (GM + UB workspace) form is available, which is what the Stage-2
 *    P5 probe validated on 8 fuse cores.
 */
#ifndef GBSA_ARCH20_SYNC_H
#define GBSA_ARCH20_SYNC_H

#include "kernel_operator.h"

namespace GbsaKernelArch20 {

class GbsaArch20Sync {
public:
    // MTE2 (GM -> L1/UB) -> MTE1 (L1 -> L0) producer/consumer edge.
    __aicore__ static inline void Mte2ToMte1()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    // MTE2 -> V (UB fill from GM before vector consumption).
    __aicore__ static inline void Mte2ToV()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    // MTE2 -> S (scalar read of a UB buffer filled from GM).
    __aicore__ static inline void Mte2ToS()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }

    // V -> MTE3 (UB results before UB -> GM).
    __aicore__ static inline void VToMte3()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    }

    // MTE3 -> V (UB scratch reuse after UB -> GM).
    __aicore__ static inline void Mte3ToV()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    // MTE3 -> S: FD partial GM stores complete before this core's barrier arrival
    // (the combine must read fully written partials; without this ordering the
    // double-run output is not bit-identical).
    __aicore__ static inline void Mte3ToS()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }

    // MTE3 -> MTE2 (GM relay product before the GM -> L1 reload, e.g. P relay).
    __aicore__ static inline void Mte3ToMte2()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    // Full stage barrier. Used between Matmul readout and vector work, and
    // between vector work and the next cube stage.
    __aicore__ static inline void StageBarrier()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Fuse-core soft barrier. `gmBarrier` must hold 8 int32 words per core and
    // must start all-zero for the first launch (the runtime workspace contract
    // used by lightning_indexer_v2 on the same target).
    __aicore__ static inline void SoftBarrier(const AscendC::GlobalTensor<int32_t>& gmBarrier,
                                              const AscendC::LocalTensor<int32_t>& ubBarrier, uint32_t coreNum)
    {
        AscendC::SyncAll(gmBarrier, ubBarrier, static_cast<int32_t>(coreNum));
    }
};

} // namespace GbsaKernelArch20

#endif // GBSA_ARCH20_SYNC_H
