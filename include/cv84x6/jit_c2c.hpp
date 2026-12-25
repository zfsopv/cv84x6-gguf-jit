#pragma once

// SPDX-License-Identifier: Apache-2.0
//
// CV84X6 N-Chip (2-chip & 4-chip) Hardware C2C CDMA Collective Primitives.
// Preserves 100% bit-exact behavior of legacy 2-chip primitives declared in
// cv84x6/isa.hpp while extending TP=4 / PP=4 execution to 4-chip Ring/Switch
// and 4-chip PCIe Cascade topologies.

#include "cv84x6/isa.hpp"
#include "cv84x6/runtime.hpp"

#include <cstdint>

namespace cv84x6 {

enum class C2cAllReduceAlgo : uint8_t {
    Ring    = 0, // 4-chip PCIe Switch / Ring: 3-step Reduce-Scatter + 3-step AllGather
    Cascade = 1, // 4-chip PCIe Cascade (0<->1<->2<->3): 3-stage Meet-in-the-Middle chain
};

// Emit 4-chip BF16 AllReduce (Sum) over hardware C2C CDMA links into `cmd` for logical `rank` in [0..3].
// - Ring mode: 3-step Ring Reduce-Scatter + 3-step Ring AllGather (bandwidth-optimal 1.5x volume,
//   strictly 1-hop r -> (r+1)%4; falls back to Cascade for tiny payloads n_elems < 4).
// - Cascade mode: 3-stage Meet-in-the-Middle chain on 0<->1<->2<->3 (Stage 0: 0->1 & 3->2 Add;
//   Stage 1: 1<->2 bidirectional Add; Stage 2: 1->0 & 2->3 Nop broadcast). Zero 3<->0 link required.
void emit_c2c_allreduce_4chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              C2cAllReduceAlgo algo,
                              uint8_t ddr_tag,
                              uint64_t src_off,
                              uint64_t dst_off,
                              uint32_t n_elems,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier = false);

// Generic N-chip (N=2 or N=4) BF16 AllReduce dispatcher.
// N=2 delegates verbatim to emit_c2c_allreduce_bf16_2chip (100% zero regression).
void emit_c2c_allreduce_bf16_nchip(MultiCoreCmdBuffer& cmd,
                                   size_t n_ranks,
                                   uint32_t rank,
                                   C2cTopologyKind topo_kind,
                                   uint8_t ddr_tag,
                                   uint64_t src_off,
                                   uint64_t dst_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq,
                                   bool skip_start_barrier = false);

} // namespace cv84x6
