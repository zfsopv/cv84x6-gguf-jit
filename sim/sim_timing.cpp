#include "sim_timing.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace cv84x6::sim {

SimTimingEngine::SimTimingEngine(const SimHwProfile& profile, const SimTopologyConfig& topo)
    : profile_(profile), topo_(topo) {}

double SimTimingEngine::bdc_op_duration_ns(const SimDecodedBdc& cmd, uint64_t& out_flops) const noexcept {
    out_flops = 0;
    const double freq_ghz = std::max(0.1, profile_.tiu_freq_ghz);
    const double ns_per_cycle = 1.0 / freq_ghz;

    switch (cmd.kind) {
        case SimBdcKind::Sys:
            return 4.0 * ns_per_cycle;

        case SimBdcKind::Mm2: {
            const auto& d = cmd.mm2;
            const uint64_t M = d.res0_c;
            const uint64_t N = d.res0_w;
            uint64_t K = 1;
            if (d.tsk_eu_typ == Mm2EuType::NN) {
                K = d.opd1_c;
            } else {
                K = d.opd1_w;
            }
            const uint64_t macs = M * N * K;
            out_flops = 2ULL * macs;

            double peak_macs = profile_.bf16_macs_per_cycle;
            if (d.opt_opd0_prec == TiuPrec::Fp32 && d.opt_opd1_prec == TiuPrec::Fp32) {
                peak_macs = profile_.fp32_macs_per_cycle;
            } else if ((d.opt_opd0_prec == TiuPrec::Int8 || d.opt_opd0_prec == TiuPrec::Int4) &&
                       (d.opt_opd1_prec == TiuPrec::Int8 || d.opt_opd1_prec == TiuPrec::Int4)) {
                peak_macs = profile_.int8_macs_per_cycle;
            }

            // Lane/EU tiling efficiency: 16 lanes along M/C and 16-elem BF16 EU along N/W.
            const double m_eff = static_cast<double>(M) / static_cast<double>(align_up(static_cast<uint32_t>(M), kNpuNum));
            const double n_eff = static_cast<double>(N) / static_cast<double>(align_up(static_cast<uint32_t>(N), 16u));
            const double util = std::max(0.12, m_eff * n_eff);
            const double cycles = static_cast<double>(macs) / std::max(1.0, peak_macs * util);
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::RqDq: {
            const auto& d = cmd.rq_dq;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            out_flops = 2ULL * elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.dq2_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Ar: {
            const auto& d = cmd.ar;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            out_flops = elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.ar_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Sfu: {
            const auto& d = cmd.sfu;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            out_flops = 8ULL * elems;
            const double cycles = static_cast<double>(elems) / std::max(1.0, profile_.sfu_elems_per_cycle);
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Reduce: {
            const auto& d = cmd.reduce;
            const uint64_t elems = static_cast<uint64_t>(d.opd0_n) * d.opd0_c * d.opd0_h * d.opd0_w;
            out_flops = elems;
            const double cycles = static_cast<double>(elems) / std::max(1.0, profile_.reduce_elems_per_cycle);
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Cmp: {
            const auto& d = cmd.cmp;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            out_flops = elems;
            const double cycles = static_cast<double>(elems) / std::max(1.0, profile_.ar_elems_per_cycle);
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::CwBc: {
            const auto& d = cmd.cw_bc;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            const double cycles = static_cast<double>(elems) / std::max(1.0, profile_.cwbc_elems_per_cycle);
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        default:
            return profile_.tiu_cmd_startup_ns;
    }
}

double SimTimingEngine::gdma_op_duration_ns(const SimDecodedGdma& cmd,
                                            uint32_t concurrent_ddr_cores,
                                            uint64_t& out_ddr_bytes,
                                            uint64_t& out_l2_bytes,
                                            bool& out_uses_ddr) const noexcept {
    out_ddr_bytes = 0;
    out_l2_bytes = 0;
    out_uses_ddr = false;
    if (cmd.kind == SimGdmaKind::Sys) {
        return 4.0 / std::max(0.1, profile_.tiu_freq_ghz);
    }

    auto classify_space = [](uint64_t addr45) -> int {
        const uint8_t tag = extract_tag(addr45);
        if (tag == kTagLocalMem) return 0; // LMEM
        if (tag == kTagL2Sram || (tag == 0u && addr45 >= kL2SramBaseAddr &&
                                  addr45 < kL2SramBaseAddr + kL2SramSizeBytes)) {
            return 1; // L2 SRAM
        }
        return 2; // DDR / ION
    };

    uint64_t total_bytes = 0;
    uint64_t inner_burst_bytes = 256;
    bool is_strided = false;
    bool is_gather = false;
    int src_sp = 0;
    int dst_sp = 0;

    if (cmd.kind == SimGdmaKind::Tensor || cmd.kind == SimGdmaKind::Matrix) {
        const bool is_mat = (cmd.kind == SimGdmaKind::Matrix);
        const DmaFormat fmt = is_mat ? cmd.matrix.src_data_format : cmd.tensor.src_data_format;
        const uint64_t elem_b = std::max<uint64_t>(1u, sim_dma_format_bits(fmt) / 8u);
        const uint64_t dn = is_mat ? cmd.matrix.dst_nsize : cmd.tensor.dst_nsize;
        const uint64_t dc = is_mat ? cmd.matrix.dst_csize : cmd.tensor.dst_csize;
        const uint64_t dh = is_mat ? cmd.matrix.dst_hsize : cmd.tensor.dst_hsize;
        const uint64_t dw = is_mat ? cmd.matrix.dst_wsize : cmd.tensor.dst_wsize;
        const uint32_t sws = is_mat ? cmd.matrix.src_wstride : cmd.tensor.src_wstride;
        const uint32_t dws = is_mat ? cmd.matrix.dst_wstride : cmd.tensor.dst_wstride;
        const uint8_t fill_en = is_mat ? cmd.matrix.fill_constant_en : cmd.tensor.fill_constant_en;
        const uint64_t s_addr = is_mat ? cmd.matrix.src_addr : cmd.tensor.src_addr;
        const uint64_t d_addr = is_mat ? cmd.matrix.dst_addr : cmd.tensor.dst_addr;

        total_bytes = dn * dc * dh * dw * elem_b;
        inner_burst_bytes = std::max<uint64_t>(elem_b, dw * elem_b);
        is_strided = ((sws > 1u && !fill_en) || dws > 1u || inner_burst_bytes < 64u);
        src_sp = fill_en ? 0 : classify_space(s_addr);
        dst_sp = classify_space(d_addr);
    } else if (cmd.kind == SimGdmaKind::General) {
        const auto& d = cmd.general;
        const uint64_t elem_b = std::max<uint64_t>(1u, sim_dma_format_bits(d.src_data_format) / 8u);
        total_bytes = static_cast<uint64_t>(d.src_nsize) * d.src_csize * d.src_hsize * d.src_wsize * elem_b;
        inner_burst_bytes = total_bytes;
        src_sp = classify_space(d.src_addr);
        dst_sp = classify_space(d.dst_addr);
    } else if (cmd.kind == SimGdmaKind::Gather) {
        const auto& d = cmd.gather;
        const uint64_t elem_b = std::max<uint64_t>(1u, sim_dma_format_bits(d.src_data_format) / 8u);
        total_bytes = static_cast<uint64_t>(d.dst_csize) * d.dst_hsize * d.dst_wsize * elem_b;
        inner_burst_bytes = std::max<uint64_t>(elem_b, static_cast<uint64_t>(d.dst_wsize) * elem_b);
        is_gather = true;
        src_sp = classify_space(d.src_addr);
        dst_sp = classify_space(d.dst_addr);
    }

    const bool ddr_src = (src_sp == 2);
    const bool ddr_dst = (dst_sp == 2);
    const bool l2_touch = (src_sp == 1 || dst_sp == 1);

    if (ddr_src || ddr_dst) {
        out_uses_ddr = true;
        const uint64_t traffic_bytes = (ddr_src && ddr_dst) ? (2ULL * total_bytes) : total_bytes;
        out_ddr_bytes = traffic_bytes;
        if (l2_touch) out_l2_bytes = total_bytes;

        const uint32_t conc = std::max<uint32_t>(1u, concurrent_ddr_cores);
        const double per_core_bw = profile_.ddr_aggregate_bw_gbps(conc) / static_cast<double>(conc);
        const double burst_eff = static_cast<double>(inner_burst_bytes) /
                                 (static_cast<double>(inner_burst_bytes) + profile_.gdma_burst_half_bytes);
        double eff = std::max(0.15, burst_eff);
        if (is_gather) {
            eff *= profile_.gdma_gather_eff;
        } else if (is_strided) {
            eff *= profile_.gdma_strided_eff;
        }
        const double eff_bw_gbps = std::max(0.5, per_core_bw * eff);
        // bytes / (GB/s) = ns (since 1 GB/s = 1 B/ns)
        return profile_.gdma_setup_ns + static_cast<double>(traffic_bytes) / eff_bw_gbps;
    }

    if (l2_touch) {
        out_l2_bytes = total_bytes;
        return profile_.l2_sram_lat_ns + static_cast<double>(total_bytes) / std::max(1.0, profile_.l2_sram_bw_gbps);
    }

    // LMEM-to-LMEM internal copy
    return profile_.gdma_setup_ns * 0.5 + static_cast<double>(total_bytes) / std::max(1.0, profile_.lmem_bw_gbps);
}

namespace {

void infer_phase_and_tokens(const std::array<std::vector<SimDecodedBdc>, kCoreNum>& bdc_streams,
                            uint32_t num_cores,
                            uint64_t total_tiu_flops,
                            uint64_t total_ddr_bytes,
                            SimPhaseKind& out_phase,
                            uint32_t& out_tokens) noexcept {
    // Classify Prefill vs Decode strictly by physical arithmetic intensity (FLOPs / DDR byte)
    // and large-GEMM M-dimension distribution (zero model-name hardcoding):
    //   - Decode (B=1..8): memory-bandwidth bound, AI ~ 1..14 FLOPs/Byte, projection M <= 8
    //   - Prefill (M>=16): higher reuse across tokens, AI >= 14 FLOPs/Byte, projection M >= 16
    uint32_t min_proj_m = UINT32_MAX;
    uint32_t max_proj_m = 0;
    uint32_t proj_mm2_count = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        for (const auto& b : bdc_streams[c]) {
            if (b.kind == SimBdcKind::Mm2) {
                const uint32_t k_dim = (b.mm2.tsk_eu_typ == Mm2EuType::NN) ? b.mm2.opd1_c : b.mm2.opd1_w;
                if (b.mm2.res0_w >= 64u && k_dim >= 64u) {
                    ++proj_mm2_count;
                    min_proj_m = std::min<uint32_t>(min_proj_m, b.mm2.res0_c);
                    max_proj_m = std::max<uint32_t>(max_proj_m, b.mm2.res0_c);
                }
            }
        }
    }
    const double ai = (total_ddr_bytes > 0)
                          ? (static_cast<double>(total_tiu_flops) / static_cast<double>(total_ddr_bytes))
                          : 0.0;
    if (proj_mm2_count > 0 && ai >= 14.0) {
        out_phase = SimPhaseKind::Prefill;
        out_tokens = std::max<uint32_t>(1u, max_proj_m);
    } else if (proj_mm2_count == 0 && ai >= 14.0) {
        out_phase = SimPhaseKind::Prefill;
        out_tokens = 16u;
    } else {
        out_phase = SimPhaseKind::Decode;
        // Single-token decode (even with 2-row padded/GQA tiles) produces 1 token per fused launch;
        // only explicit multi-sequence batch decode (M in [4, 8]) scales tokens per launch.
        const uint32_t est_b =
            (min_proj_m != UINT32_MAX && min_proj_m >= 4u && min_proj_m <= 8u) ? min_proj_m : 1u;
        out_tokens = std::max<uint32_t>(1u, est_b);
    }
}

} // namespace

LaunchTimingSample SimTimingEngine::simulate_single_chip_launch(
    int dev_id,
    uint32_t num_cores,
    const std::array<std::vector<SimDecodedBdc>, kCoreNum>& bdc_streams,
    const std::array<std::vector<SimDecodedGdma>, kCoreNum>& gdma_streams,
    uint32_t group_repeat) {
    LaunchTimingSample out;
    out.dev_id = dev_id;
    out.num_cores = num_cores;
    const uint32_t nc = std::min<uint32_t>(num_cores, kCoreNum);
    const uint32_t reps = std::max<uint32_t>(1u, group_repeat);

    std::array<size_t, kCoreNum> bdc_pc{};
    std::array<size_t, kCoreNum> gdma_pc{};
    std::array<double, kCoreNum> t_bdc{};
    std::array<double, kCoreNum> t_gdma{};
    std::array<double, kCoreNum> active_bdc{};
    std::array<double, kCoreNum> active_gdma{};

    std::array<std::vector<double>, kCoreNum> bdc_done_ts;
    std::array<std::vector<double>, kCoreNum> gdma_done_ts;
    for (uint32_t c = 0; c < nc; ++c) {
        bdc_done_ts[c].resize(bdc_streams[c].size() + 1u, 0.0);
        gdma_done_ts[c].resize(gdma_streams[c].size() + 1u, 0.0);
    }

    // Track per-msg_id barrier arrival times across rounds.
    std::array<uint32_t, 512> total_sends{};
    std::array<std::vector<double>, 512> barrier_max_ts;
    std::array<std::array<uint32_t, 512>, kCoreNum * 2u> wait_round{};

    uint64_t total_ddr_b = 0;
    uint64_t total_l2_b = 0;
    uint64_t total_flops = 0;
    uint64_t total_bdc = 0;
    uint64_t total_gdma = 0;
    uint64_t total_sync = 0;

    // Count how many cores have active DDR traffic to estimate shared LPDDR5X concurrency.
    uint32_t active_ddr_cores = 0;
    for (uint32_t c = 0; c < nc; ++c) {
        if (!gdma_streams[c].empty()) ++active_ddr_cores;
    }
    if (active_ddr_cores == 0u) active_ddr_cores = 1u;

    while (true) {
        bool progressed = false;
        bool any_active = false;

        for (uint32_t c = 0; c < nc; ++c) {
            // Advance BDC engine on core c
            while (bdc_pc[c] < bdc_streams[c].size()) {
                any_active = true;
                const auto& b = bdc_streams[c][bdc_pc[c]];
                const uint32_t req_gdma =
                    (b.kind == SimBdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                if (gdma_pc[c] < req_gdma) break;

                double start = t_bdc[c];
                if (req_gdma > 0 && req_gdma <= gdma_done_ts[c].size() - 1u) {
                    start = std::max(start, gdma_done_ts[c][req_gdma]);
                }

                if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                    const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                    const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                    const uint32_t eng = c * 2u;
                    const uint32_t rnd = wait_round[eng][mid];
                    if (total_sends[mid] < (rnd + 1u) * cnt) break;
                    double b_ts = (rnd < barrier_max_ts[mid].size()) ? barrier_max_ts[mid][rnd] : start;
                    t_bdc[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                    wait_round[eng][mid]++;
                } else if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                    const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                    const uint32_t cnt = std::max<uint32_t>(1u, static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu));
                    const uint32_t rnd = total_sends[mid] / cnt;
                    if (barrier_max_ts[mid].size() <= rnd) barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                    barrier_max_ts[mid][rnd] = std::max(barrier_max_ts[mid][rnd], start);
                    total_sends[mid]++;
                    total_sync++;
                    t_bdc[c] = start + 4.0;
                } else {
                    uint64_t flops = 0;
                    const double dur = bdc_op_duration_ns(b, flops);
                    t_bdc[c] = start + dur;
                    active_bdc[c] += dur;
                    total_flops += flops;
                }

                bdc_pc[c]++;
                bdc_done_ts[c][bdc_pc[c]] = t_bdc[c];
                total_bdc++;
                progressed = true;
            }

            // Advance GDMA engine on core c
            while (gdma_pc[c] < gdma_streams[c].size()) {
                any_active = true;
                const auto& g = gdma_streams[c][gdma_pc[c]];
                const uint32_t req_bdc =
                    (g.kind == SimGdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                if (bdc_pc[c] < req_bdc) break;

                double start = t_gdma[c];
                if (req_bdc > 0 && req_bdc <= bdc_done_ts[c].size() - 1u) {
                    start = std::max(start, bdc_done_ts[c][req_bdc]);
                }

                if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                    const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                    const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                    const uint32_t eng = c * 2u + 1u;
                    const uint32_t rnd = wait_round[eng][mid];
                    if (total_sends[mid] < (rnd + 1u) * cnt) break;
                    double b_ts = (rnd < barrier_max_ts[mid].size()) ? barrier_max_ts[mid][rnd] : start;
                    t_gdma[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                    wait_round[eng][mid]++;
                } else if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                    const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                    const uint32_t cnt = std::max<uint32_t>(
                        1u, static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu));
                    const uint32_t rnd = total_sends[mid] / cnt;
                    if (barrier_max_ts[mid].size() <= rnd) barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                    barrier_max_ts[mid][rnd] = std::max(barrier_max_ts[mid][rnd], start);
                    total_sends[mid]++;
                    total_sync++;
                    t_gdma[c] = start + 4.0;
                } else {
                    uint64_t ddr_b = 0, l2_b = 0;
                    bool uses_ddr = false;
                    const double dur = gdma_op_duration_ns(g, active_ddr_cores, ddr_b, l2_b, uses_ddr);
                    t_gdma[c] = start + dur;
                    active_gdma[c] += dur;
                    total_ddr_b += ddr_b;
                    total_l2_b += l2_b;
                }

                gdma_pc[c]++;
                gdma_done_ts[c][gdma_pc[c]] = t_gdma[c];
                total_gdma++;
                progressed = true;
            }
        }

        if (!any_active || !progressed) break;
    }

    double makespan_ns = 0.0;
    double sum_tiu_ns = 0.0;
    double sum_gdma_ns = 0.0;
    for (uint32_t c = 0; c < nc; ++c) {
        makespan_ns = std::max(makespan_ns, std::max(t_bdc[c], t_gdma[c]));
        sum_tiu_ns += active_bdc[c];
        sum_gdma_ns += active_gdma[c];
    }

    const double avg_tiu_ns = (nc > 0) ? (sum_tiu_ns / nc) : 0.0;
    const double avg_gdma_ns = (nc > 0) ? (sum_gdma_ns / nc) : 0.0;
    const double busy_union_ns = std::min(makespan_ns, std::max(avg_tiu_ns, avg_gdma_ns));
    const double bubble_ns = std::max(0.0, makespan_ns - busy_union_ns);

    const double scale = static_cast<double>(reps);
    out.tiu_ms = (avg_tiu_ns * scale) * 1e-6;
    out.gdma_ms = (avg_gdma_ns * scale) * 1e-6;
    out.bubble_ms = (bubble_ns * scale) * 1e-6;
    out.fw_ms = profile_.fw_launch_us(nc) * 1e-3;
    out.host_ms = profile_.host_dispatch_us * 1e-3;
    out.total_ms = (makespan_ns * scale) * 1e-6 + out.fw_ms + out.host_ms;
    out.bdc_cmds = total_bdc * reps;
    out.gdma_cmds = total_gdma * reps;
    out.msg_sync_barriers = total_sync * reps;
    out.ddr_bytes = total_ddr_b * reps;
    out.l2_bytes = total_l2_b * reps;
    out.tiu_flops = total_flops * reps;

    infer_phase_and_tokens(bdc_streams, nc, total_flops, total_ddr_b, out.phase, out.inferred_tokens);
    return out;
}

LaunchTimingSample SimTimingEngine::simulate_multi_chip_launch(
    uint32_t chip_num,
    uint32_t num_cores,
    const std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>>& rank_bdc,
    const std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>>& rank_gdma,
    const std::vector<std::vector<SimDecodedCdma>>& rank_cdma) {
    LaunchTimingSample out;
    out.dev_id = 0;
    out.num_cores = num_cores;
    const uint32_t nr = std::min<uint32_t>(chip_num, static_cast<uint32_t>(rank_bdc.size()));
    const uint32_t nc = std::min<uint32_t>(num_cores, kCoreNum);
    if (nr == 0u) return out;

    struct RankClock {
        std::array<size_t, kCoreNum> bdc_pc{};
        std::array<size_t, kCoreNum> gdma_pc{};
        size_t cdma_pc = 0;
        std::array<double, kCoreNum> t_bdc{};
        std::array<double, kCoreNum> t_gdma{};
        double t_cdma = 0.0;
        std::array<double, kCoreNum> active_bdc{};
        std::array<double, kCoreNum> active_gdma{};
        double active_cdma = 0.0;
        std::array<std::vector<double>, kCoreNum> bdc_done_ts;
        std::array<std::vector<double>, kCoreNum> gdma_done_ts;
        std::array<uint32_t, 512> total_sends{};
        std::array<std::vector<double>, 512> barrier_max_ts;
        std::array<std::array<uint32_t, 512>, kCoreNum * 2u + 1u> wait_round{};
    };

    std::vector<RankClock> ranks(nr);
    for (uint32_t r = 0; r < nr; ++r) {
        for (uint32_t c = 0; c < nc; ++c) {
            ranks[r].bdc_done_ts[c].resize(rank_bdc[r][c].size() + 1u, 0.0);
            ranks[r].gdma_done_ts[c].resize(rank_gdma[r][c].size() + 1u, 0.0);
        }
    }

    uint64_t total_ddr_b = 0;
    uint64_t total_l2_b = 0;
    uint64_t total_flops = 0;
    uint64_t total_bdc = 0;
    uint64_t total_gdma = 0;
    uint64_t total_cdma = 0;
    uint64_t total_sync = 0;

    while (true) {
        bool progressed = false;
        bool any_active = false;

        for (uint32_t r = 0; r < nr; ++r) {
            auto& rk = ranks[r];
            for (uint32_t c = 0; c < nc; ++c) {
                while (rk.bdc_pc[c] < rank_bdc[r][c].size()) {
                    any_active = true;
                    const auto& b = rank_bdc[r][c][rk.bdc_pc[c]];
                    const uint32_t req_gdma =
                        (b.kind == SimBdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                    if (rk.gdma_pc[c] < req_gdma) break;
                    double start = rk.t_bdc[c];
                    if (req_gdma > 0 && req_gdma <= rk.gdma_done_ts[c].size() - 1u) {
                        start = std::max(start, rk.gdma_done_ts[c][req_gdma]);
                    }
                    if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u;
                        const uint32_t rnd = rk.wait_round[eng][mid];
                        if (rk.total_sends[mid] < (rnd + 1u) * cnt) break;
                        double b_ts = (rnd < rk.barrier_max_ts[mid].size()) ? rk.barrier_max_ts[mid][rnd] : start;
                        rk.t_bdc[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                        rk.wait_round[eng][mid]++;
                    } else if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        const uint32_t cnt = std::max<uint32_t>(1u, static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu));
                        const uint32_t rnd = rk.total_sends[mid] / cnt;
                        if (rk.barrier_max_ts[mid].size() <= rnd) rk.barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                        rk.barrier_max_ts[mid][rnd] = std::max(rk.barrier_max_ts[mid][rnd], start);
                        rk.total_sends[mid]++;
                        total_sync++;
                        rk.t_bdc[c] = start + 4.0;
                    } else {
                        uint64_t flops = 0;
                        const double dur = bdc_op_duration_ns(b, flops);
                        rk.t_bdc[c] = start + dur;
                        rk.active_bdc[c] += dur;
                        total_flops += flops;
                    }
                    rk.bdc_pc[c]++;
                    rk.bdc_done_ts[c][rk.bdc_pc[c]] = rk.t_bdc[c];
                    total_bdc++;
                    progressed = true;
                }

                while (rk.gdma_pc[c] < rank_gdma[r][c].size()) {
                    any_active = true;
                    const auto& g = rank_gdma[r][c][rk.gdma_pc[c]];
                    const uint32_t req_bdc =
                        (g.kind == SimGdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                    if (rk.bdc_pc[c] < req_bdc) break;
                    double start = rk.t_gdma[c];
                    if (req_bdc > 0 && req_bdc <= rk.bdc_done_ts[c].size() - 1u) {
                        start = std::max(start, rk.bdc_done_ts[c][req_bdc]);
                    }
                    if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u + 1u;
                        const uint32_t rnd = rk.wait_round[eng][mid];
                        if (rk.total_sends[mid] < (rnd + 1u) * cnt) break;
                        double b_ts = (rnd < rk.barrier_max_ts[mid].size()) ? rk.barrier_max_ts[mid][rnd] : start;
                        rk.t_gdma[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                        rk.wait_round[eng][mid]++;
                    } else if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        const uint32_t cnt = std::max<uint32_t>(
                            1u, static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu));
                        const uint32_t rnd = rk.total_sends[mid] / cnt;
                        if (rk.barrier_max_ts[mid].size() <= rnd) rk.barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                        rk.barrier_max_ts[mid][rnd] = std::max(rk.barrier_max_ts[mid][rnd], start);
                        rk.total_sends[mid]++;
                        total_sync++;
                        rk.t_gdma[c] = start + 4.0;
                    } else {
                        uint64_t ddr_b = 0, l2_b = 0;
                        bool uses_ddr = false;
                        const double dur = gdma_op_duration_ns(g, nc, ddr_b, l2_b, uses_ddr);
                        rk.t_gdma[c] = start + dur;
                        rk.active_gdma[c] += dur;
                        total_ddr_b += ddr_b;
                        total_l2_b += l2_b;
                    }
                    rk.gdma_pc[c]++;
                    rk.gdma_done_ts[c][rk.gdma_pc[c]] = rk.t_gdma[c];
                    total_gdma++;
                    progressed = true;
                }
            }

            if (r < rank_cdma.size()) {
                while (rk.cdma_pc < rank_cdma[r].size()) {
                    any_active = true;
                    const auto& cd = rank_cdma[r][rk.cdma_pc];
                    if (cd.kind != SimCdmaKind::Sys) break;
                    if (cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg) {
                        const uint16_t mid = cd.sys.msg_id;
                        const uint32_t cnt = cd.sys.msg_cnt;
                        const uint32_t eng = kCoreNum * 2u;
                        const uint32_t rnd = rk.wait_round[eng][mid];
                        if (rk.total_sends[mid] < (rnd + 1u) * cnt) break;
                        double b_ts = (rnd < rk.barrier_max_ts[mid].size()) ? rk.barrier_max_ts[mid][rnd] : rk.t_cdma;
                        rk.t_cdma = std::max(rk.t_cdma, b_ts) + profile_.msg_sync_ns;
                        rk.wait_round[eng][mid]++;
                    } else if (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) {
                        const uint16_t mid = cd.sys.msg_id;
                        const uint32_t cnt = std::max<uint32_t>(1u, static_cast<uint32_t>(cd.sys.msg_cnt));
                        const uint32_t rnd = rk.total_sends[mid] / cnt;
                        if (rk.barrier_max_ts[mid].size() <= rnd) rk.barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                        rk.barrier_max_ts[mid][rnd] = std::max(rk.barrier_max_ts[mid][rnd], rk.t_cdma);
                        rk.total_sends[mid]++;
                        total_sync++;
                        rk.t_cdma += 4.0;
                    }
                    rk.cdma_pc++;
                    total_cdma++;
                    progressed = true;
                }
            }
        }

        // Synchronized cross-chip CDMA Send+Recv rendezvous across all ranks
        bool all_cdma_ready = (rank_cdma.size() >= nr);
        for (uint32_t r = 0; r < nr && all_cdma_ready; ++r) {
            if (ranks[r].cdma_pc + 1u >= rank_cdma[r].size() ||
                rank_cdma[r][ranks[r].cdma_pc].kind != SimCdmaKind::Send ||
                rank_cdma[r][ranks[r].cdma_pc + 1u].kind != SimCdmaKind::Recv) {
                all_cdma_ready = false;
            }
        }
        if (all_cdma_ready) {
            double rendezvous_start = 0.0;
            uint64_t max_bytes = 0;
            for (uint32_t r = 0; r < nr; ++r) {
                rendezvous_start = std::max(rendezvous_start, ranks[r].t_cdma);
                const auto& s = rank_cdma[r][ranks[r].cdma_pc].send;
                const uint64_t elem_b = std::max<uint64_t>(1u, sim_dma_format_bits(s.src_data_format) / 8u);
                max_bytes = std::max(max_bytes, static_cast<uint64_t>(s.n_elems) * elem_b);
            }

            // Compute interconnect duration according to physical topology
            double xfer_ns = 0.0;
            if (topo_.kind == SimTopoKind::DualC2c || nr == 2u) {
                xfer_ns = (profile_.c2c_lat_us + profile_.c2c_pingpong_us) * 1e3 +
                          static_cast<double>(max_bytes) / std::max(0.5, profile_.c2c_bw_gbps);
            } else if (topo_.kind == SimTopoKind::QuadPcieSw) {
                const double eff_bw = std::min(profile_.pcie_sw_ep_bw_gbps,
                                               profile_.pcie_sw_fabric_bw_gbps / static_cast<double>(nr));
                xfer_ns = (profile_.pcie_sw_hop_lat_us + profile_.c2c_lat_us) * 1e3 +
                          static_cast<double>(max_bytes) / std::max(0.5, eff_bw);
            } else {
                // QuadPcieCascade ring/cascade step: average hop overhead + link sharing
                const double hop_mult = (nr > 2u) ? 1.5 : 1.0;
                xfer_ns = (profile_.pcie_cascade_hop_lat_us * hop_mult) * 1e3 +
                          static_cast<double>(max_bytes) / std::max(0.5, profile_.pcie_cascade_link_bw_gbps);
            }

            for (uint32_t r = 0; r < nr; ++r) {
                ranks[r].t_cdma = rendezvous_start + xfer_ns;
                ranks[r].active_cdma += xfer_ns;
                ranks[r].cdma_pc += 2u;
                total_cdma += 2u;
            }
            progressed = true;
        }

        if (!any_active || !progressed) break;
    }

    double makespan_ns = 0.0;
    double sum_tiu_ns = 0.0;
    double sum_gdma_ns = 0.0;
    double max_cdma_ns = 0.0;
    for (uint32_t r = 0; r < nr; ++r) {
        max_cdma_ns = std::max(max_cdma_ns, ranks[r].active_cdma);
        makespan_ns = std::max(makespan_ns, ranks[r].t_cdma);
        for (uint32_t c = 0; c < nc; ++c) {
            makespan_ns = std::max(makespan_ns, std::max(ranks[r].t_bdc[c], ranks[r].t_gdma[c]));
            sum_tiu_ns += ranks[r].active_bdc[c];
            sum_gdma_ns += ranks[r].active_gdma[c];
        }
    }

    const double avg_tiu_ns = sum_tiu_ns / std::max<double>(1.0, static_cast<double>(nr * nc));
    const double avg_gdma_ns = sum_gdma_ns / std::max<double>(1.0, static_cast<double>(nr * nc));
    const double busy_union_ns = std::min(makespan_ns, std::max({avg_tiu_ns, avg_gdma_ns, max_cdma_ns}));
    const double bubble_ns = std::max(0.0, makespan_ns - busy_union_ns);

    out.tiu_ms = avg_tiu_ns * 1e-6;
    out.gdma_ms = avg_gdma_ns * 1e-6;
    out.interconnect_ms = max_cdma_ns * 1e-6;
    out.bubble_ms = bubble_ns * 1e-6;
    out.fw_ms = profile_.fw_launch_us(nc) * 1e-3;
    out.host_ms = profile_.host_dispatch_us * 1e-3;
    out.total_ms = makespan_ns * 1e-6 + out.fw_ms + out.host_ms;
    out.bdc_cmds = total_bdc;
    out.gdma_cmds = total_gdma;
    out.cdma_cmds = total_cdma;
    out.msg_sync_barriers = total_sync;
    out.ddr_bytes = total_ddr_b;
    out.l2_bytes = total_l2_b;
    out.tiu_flops = total_flops;

    infer_phase_and_tokens(rank_bdc[0], nc, total_flops / nr, total_ddr_b / nr,
                           out.phase, out.inferred_tokens);
    return out;
}

double SimTimingEngine::record_interconnect_transfer(int src_dev, int dst_dev, uint64_t bytes,
                                                     bool is_direct_mmap, bool is_allreduce,
                                                     uint32_t concurrent_flows) {
    if (bytes == 0 || src_dev == dst_dev) return 0.0;
    const uint32_t flows = std::max<uint32_t>(1u, concurrent_flows);
    double dur_ns = 0.0;

    std::lock_guard<std::mutex> lk(mu_);
    if (topo_.kind == SimTopoKind::DualC2c && !is_direct_mmap) {
        dur_ns = profile_.c2c_lat_us * 1e3 +
                 static_cast<double>(bytes) / std::max(0.5, profile_.c2c_bw_gbps);
    } else if (topo_.kind == SimTopoKind::QuadPcieSw) {
        // 1-hop PCIe Switch: bounded by min(EP link BW, Switch/RC shared BW / concurrent_flows)
        const double ep_bw = profile_.pcie_sw_ep_bw_gbps;
        const double fabric_share = profile_.pcie_sw_fabric_bw_gbps / static_cast<double>(flows);
        const double eff_bw = std::min(ep_bw, fabric_share);
        dur_ns = (profile_.pcie_host_lat_us + profile_.pcie_sw_hop_lat_us) * 1e3 +
                 static_cast<double>(bytes) / std::max(0.5, eff_bw);
        if (is_allreduce) {
            dur_ns += static_cast<double>(bytes) / std::max(1.0, profile_.host_bf16_reduce_gbps);
        }
        const int s_idx = std::clamp(src_dev, 0, 3);
        const int d_idx = std::clamp(dst_dev, 0, 3);
        const double start = std::max({ep_link_clock_ns_[s_idx], ep_link_clock_ns_[d_idx], switch_fabric_clock_ns_});
        const double finish = start + dur_ns;
        ep_link_clock_ns_[s_idx] = finish;
        ep_link_clock_ns_[d_idx] = finish;
        switch_fabric_clock_ns_ = start + dur_ns / static_cast<double>(flows);
    } else if (topo_.kind == SimTopoKind::QuadPcieCascade) {
        // Daisy-chain cascade: hop = |src - dst|, traverses each intermediate link [lo..hi-1]
        const int lo = std::clamp(std::min(src_dev, dst_dev), 0, 3);
        const int hi = std::clamp(std::max(src_dev, dst_dev), 0, 3);
        const int hops = std::max(1, hi - lo);
        const double eff_bw = profile_.pcie_cascade_link_bw_gbps / static_cast<double>(flows);
        dur_ns = (profile_.pcie_host_lat_us + static_cast<double>(hops) * profile_.pcie_cascade_hop_lat_us) * 1e3 +
                 static_cast<double>(bytes) / std::max(0.5, eff_bw);
        if (is_allreduce) {
            dur_ns += static_cast<double>(bytes) / std::max(1.0, profile_.host_bf16_reduce_gbps);
        }
        double bottleneck_start = 0.0;
        for (int k = lo; k < hi && k < 3; ++k) {
            bottleneck_start = std::max(bottleneck_start, cascade_link_clock_ns_[k]);
        }
        const double finish = bottleneck_start + dur_ns;
        for (int k = lo; k < hi && k < 3; ++k) {
            cascade_link_clock_ns_[k] = finish;
        }
    } else if (is_direct_mmap) {
        dur_ns = profile_.pcie_direct_lat_us * 1e3 +
                 static_cast<double>(bytes) / std::max(0.5, profile_.pcie_direct_bw_gbps);
        if (is_allreduce) {
            dur_ns += static_cast<double>(bytes) / std::max(1.0, profile_.host_bf16_reduce_gbps);
        }
    } else {
        // HostStaging: d2s + optional CPU reduce + s2d
        dur_ns = profile_.pcie_host_lat_us * 2e3 +
                 (2.0 * static_cast<double>(bytes)) / std::max(0.5, profile_.pcie_host_bw_gbps);
        if (is_allreduce) {
            dur_ns += static_cast<double>(bytes) / std::max(1.0, profile_.host_bf16_reduce_gbps);
        }
    }

    const double dur_ms = dur_ns * 1e-6;
    extra_interconnect_ms_ += dur_ms;
    extra_interconnect_bytes_ += bytes;
    return dur_ms;
}

void SimTimingEngine::commit_sample(const LaunchTimingSample& sample) {
    std::lock_guard<std::mutex> lk(mu_);
    samples_.push_back(sample);
}

void SimTimingEngine::set_runtime_meta(SimExecMode exec_mode, bool cuda_active,
                                       const std::string& gpu_name, const std::string& cuda_mem_mode,
                                       uint64_t cuda_kernels, double cuda_kernel_ms,
                                       uint64_t peak_ion_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    exec_mode_ = exec_mode;
    cuda_active_ = cuda_active;
    cuda_gpu_name_ = gpu_name;
    cuda_mem_mode_ = cuda_mem_mode;
    cuda_kernels_launched_ = cuda_kernels;
    cuda_kernel_ms_ = cuda_kernel_ms;
    peak_ion_bytes_ = peak_ion_bytes;
}

void SimTimingEngine::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    samples_.clear();
    extra_interconnect_ms_ = 0.0;
    extra_interconnect_bytes_ = 0;
    ep_link_clock_ns_.fill(0.0);
    cascade_link_clock_ns_.fill(0.0);
    switch_fabric_clock_ns_ = 0.0;
}

SimTimingSummary SimTimingEngine::summarize(uint64_t override_prefill_tokens,
                                            uint64_t override_decode_tokens) const {
    std::lock_guard<std::mutex> lk(mu_);
    SimTimingSummary s;
    s.topo = topo_.kind;
    s.exec_mode = exec_mode_;
    s.cuda_active = cuda_active_;
    s.cuda_gpu_name = cuda_gpu_name_;
    s.cuda_mem_mode = cuda_mem_mode_;
    s.cuda_kernels_launched = cuda_kernels_launched_;
    s.cuda_kernel_ms = cuda_kernel_ms_;
    s.peak_ion_bytes = peak_ion_bytes_;

    uint64_t prefill_ddr_bytes = 0;
    uint64_t decode_ddr_bytes = 0;
    uint64_t prefill_max_tokens_per_launch = 0;

    for (const auto& smp : samples_) {
        s.total_launches++;
        s.tiu_ms += smp.tiu_ms;
        s.gdma_ms += smp.gdma_ms;
        s.interconnect_ms += smp.interconnect_ms;
        s.fw_ms += smp.fw_ms;
        s.host_ms += smp.host_ms;
        s.total_ms += smp.total_ms;
        s.bubble_ms += smp.bubble_ms;
        s.total_bdc_cmds += smp.bdc_cmds;
        s.total_gdma_cmds += smp.gdma_cmds;
        s.total_cdma_cmds += smp.cdma_cmds;
        s.total_ddr_bytes += smp.ddr_bytes;
        s.total_tiu_flops += smp.tiu_flops;

        if (smp.phase == SimPhaseKind::Prefill) {
            s.prefill_launches++;
            s.prefill_tokens += smp.inferred_tokens;
            s.prefill_total_ms += smp.total_ms;
            prefill_ddr_bytes += smp.ddr_bytes;
            prefill_max_tokens_per_launch =
                std::max<uint64_t>(prefill_max_tokens_per_launch, smp.inferred_tokens);
        } else {
            s.decode_launches++;
            s.decode_tokens += smp.inferred_tokens;
            s.decode_total_ms += smp.total_ms;
            decode_ddr_bytes += smp.ddr_bytes;
        }
    }

    // When Prefill is dispatched as many per-op sub-graph launches (avg DDR/launch < 32 MiB)
    // rather than whole-model fused launches, summing per-op M overcounts tokens by #layers*#ops.
    // Reconstruct physical prefill pass count via DDR weight-streaming conservation.
    if (override_prefill_tokens == 0 && s.prefill_launches > 8u && prefill_max_tokens_per_launch > 0) {
        const uint64_t avg_prefill_ddr = prefill_ddr_bytes / s.prefill_launches;
        if (avg_prefill_ddr < (32ULL << 20)) {
            uint64_t ref_pass_ddr = (s.decode_launches > 0 && decode_ddr_bytes > 0)
                                        ? (decode_ddr_bytes / s.decode_launches)
                                        : prefill_ddr_bytes;
            if (ref_pass_ddr == 0) ref_pass_ddr = 1ULL;
            const uint64_t est_passes = std::max<uint64_t>(
                1ULL, (prefill_ddr_bytes + ref_pass_ddr / 2ULL) / ref_pass_ddr);
            s.prefill_tokens = est_passes * prefill_max_tokens_per_launch;
        }
    }

    s.interconnect_ms += extra_interconnect_ms_;
    s.total_ms += extra_interconnect_ms_;
    s.total_interconnect_bytes = extra_interconnect_bytes_;
    if (s.decode_total_ms > 0.0) {
        s.decode_total_ms += extra_interconnect_ms_;
    } else if (s.prefill_total_ms > 0.0) {
        s.prefill_total_ms += extra_interconnect_ms_;
    }

    if (override_prefill_tokens > 0) s.prefill_tokens = override_prefill_tokens;
    if (override_decode_tokens > 0) s.decode_tokens = override_decode_tokens;

    if (s.prefill_total_ms > 0.0 && s.prefill_tokens > 0) {
        s.predicted_prefill_tps = static_cast<double>(s.prefill_tokens) / (s.prefill_total_ms * 1e-3);
    }
    if (s.decode_total_ms > 0.0 && s.decode_tokens > 0) {
        s.predicted_decode_tps = static_cast<double>(s.decode_tokens) / (s.decode_total_ms * 1e-3);
    }

    if (s.total_ms > 0.0) {
        const double busy_ms = std::min(s.total_ms, std::max(s.tiu_ms, s.gdma_ms));
        s.core_utilization_pct = std::min(100.0, (busy_ms / s.total_ms) * 100.0);
        s.bubble_pct = std::min(100.0, (s.bubble_ms / s.total_ms) * 100.0);
        const double achieved_gbps = (static_cast<double>(s.total_ddr_bytes) * 1e-9) / (s.total_ms * 1e-3);
        const double total_peak_gbps = profile_.ddr_peak_gbps * static_cast<double>(std::max<size_t>(1u, topo_.num_devices()));
        s.ddr_bw_utilization_pct = std::min(100.0, (achieved_gbps / std::max(1.0, total_peak_gbps)) * 100.0);
    }

    return s;
}

namespace {

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (char c : in) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

} // namespace

std::string SimTimingEngine::to_json(const SimTimingSummary& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\n"
        << "  \"topology\": \"" << topo_name(s.topo) << "\",\n"
        << "  \"exec_mode\": \"" << exec_mode_name(s.exec_mode) << "\",\n"
        << "  \"cuda_active\": " << (s.cuda_active ? "true" : "false") << ",\n"
        << "  \"cuda_gpu_name\": \"" << json_escape(s.cuda_gpu_name) << "\",\n"
        << "  \"cuda_mem_mode\": \"" << json_escape(s.cuda_mem_mode) << "\",\n"
        << "  \"total_launches\": " << s.total_launches << ",\n"
        << "  \"prefill_launches\": " << s.prefill_launches << ",\n"
        << "  \"decode_launches\": " << s.decode_launches << ",\n"
        << "  \"prefill_tokens\": " << s.prefill_tokens << ",\n"
        << "  \"decode_tokens\": " << s.decode_tokens << ",\n"
        << "  \"prefill_total_ms\": " << s.prefill_total_ms << ",\n"
        << "  \"decode_total_ms\": " << s.decode_total_ms << ",\n"
        << "  \"predicted_prefill_tps\": " << s.predicted_prefill_tps << ",\n"
        << "  \"predicted_decode_tps\": " << s.predicted_decode_tps << ",\n"
        << "  \"breakdown_ms\": {\n"
        << "    \"tiu\": " << s.tiu_ms << ",\n"
        << "    \"gdma\": " << s.gdma_ms << ",\n"
        << "    \"interconnect\": " << s.interconnect_ms << ",\n"
        << "    \"fw\": " << s.fw_ms << ",\n"
        << "    \"host\": " << s.host_ms << ",\n"
        << "    \"bubble\": " << s.bubble_ms << ",\n"
        << "    \"total\": " << s.total_ms << "\n"
        << "  },\n"
        << "  \"utilization_pct\": {\n"
        << "    \"core\": " << s.core_utilization_pct << ",\n"
        << "    \"ddr_bandwidth\": " << s.ddr_bw_utilization_pct << ",\n"
        << "    \"bubble\": " << s.bubble_pct << "\n"
        << "  },\n"
        << "  \"counters\": {\n"
        << "    \"bdc_cmds\": " << s.total_bdc_cmds << ",\n"
        << "    \"gdma_cmds\": " << s.total_gdma_cmds << ",\n"
        << "    \"cdma_cmds\": " << s.total_cdma_cmds << ",\n"
        << "    \"ddr_bytes\": " << s.total_ddr_bytes << ",\n"
        << "    \"interconnect_bytes\": " << s.total_interconnect_bytes << ",\n"
        << "    \"tiu_flops\": " << s.total_tiu_flops << ",\n"
        << "    \"cuda_kernels_launched\": " << s.cuda_kernels_launched << ",\n"
        << "    \"cuda_kernel_ms\": " << s.cuda_kernel_ms << ",\n"
        << "    \"peak_ion_bytes\": " << s.peak_ion_bytes << "\n"
        << "  }\n"
        << "}\n";
    return oss.str();
}

bool SimTimingEngine::from_json(const std::string& json_text, SimTimingSummary& out, std::string* err) {
    out = SimTimingSummary{};
    auto find_val_pos = [&](const char* key) -> size_t {
        const std::string needle = std::string("\"") + key + "\"";
        size_t p = json_text.find(needle);
        if (p == std::string::npos) return std::string::npos;
        p = json_text.find(':', p + needle.size());
        if (p == std::string::npos) return std::string::npos;
        ++p;
        while (p < json_text.size() && (json_text[p] == ' ' || json_text[p] == '\t' ||
                                        json_text[p] == '\n' || json_text[p] == '\r')) {
            ++p;
        }
        return p;
    };
    auto parse_str = [&](const char* key, std::string& dst) -> bool {
        size_t p = find_val_pos(key);
        if (p == std::string::npos || p >= json_text.size() || json_text[p] != '"') return false;
        ++p;
        std::string v;
        while (p < json_text.size() && json_text[p] != '"') {
            if (json_text[p] == '\\' && p + 1u < json_text.size()) {
                ++p;
            }
            v.push_back(json_text[p++]);
        }
        dst = std::move(v);
        return true;
    };
    auto parse_num = [&](const char* key, double& dst) -> bool {
        size_t p = find_val_pos(key);
        if (p == std::string::npos) return false;
        char* endp = nullptr;
        double val = std::strtod(json_text.c_str() + p, &endp);
        if (endp == json_text.c_str() + p) return false;
        dst = val;
        return true;
    };
    auto parse_u64 = [&](const char* key, uint64_t& dst) -> bool {
        size_t p = find_val_pos(key);
        if (p == std::string::npos) return false;
        char* endp = nullptr;
        unsigned long long val = std::strtoull(json_text.c_str() + p, &endp, 10);
        if (endp == json_text.c_str() + p) return false;
        dst = static_cast<uint64_t>(val);
        return true;
    };
    auto parse_bool = [&](const char* key, bool& dst) -> bool {
        size_t p = find_val_pos(key);
        if (p == std::string::npos) return false;
        if (json_text.compare(p, 4, "true") == 0) { dst = true; return true; }
        if (json_text.compare(p, 5, "false") == 0) { dst = false; return true; }
        return false;
    };

    std::string topo_s, mode_s;
    if (!parse_str("topology", topo_s)) {
        if (err) *err = "Missing 'topology' field in simulator report JSON";
        return false;
    }
    try {
        out.topo = parse_topo_kind(topo_s);
        if (parse_str("exec_mode", mode_s)) {
            out.exec_mode = parse_exec_mode(mode_s);
        }
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }

    parse_bool("cuda_active", out.cuda_active);
    parse_str("cuda_gpu_name", out.cuda_gpu_name);
    parse_str("cuda_mem_mode", out.cuda_mem_mode);
    parse_u64("total_launches", out.total_launches);
    parse_u64("prefill_launches", out.prefill_launches);
    parse_u64("decode_launches", out.decode_launches);
    parse_u64("prefill_tokens", out.prefill_tokens);
    parse_u64("decode_tokens", out.decode_tokens);
    parse_num("prefill_total_ms", out.prefill_total_ms);
    parse_num("decode_total_ms", out.decode_total_ms);
    parse_num("predicted_prefill_tps", out.predicted_prefill_tps);
    parse_num("predicted_decode_tps", out.predicted_decode_tps);
    parse_num("tiu", out.tiu_ms);
    parse_num("gdma", out.gdma_ms);
    parse_num("interconnect", out.interconnect_ms);
    parse_num("fw", out.fw_ms);
    parse_num("host", out.host_ms);
    parse_num("bubble", out.bubble_ms);
    parse_num("total", out.total_ms);
    parse_num("core", out.core_utilization_pct);
    parse_num("ddr_bandwidth", out.ddr_bw_utilization_pct);
    parse_u64("bdc_cmds", out.total_bdc_cmds);
    parse_u64("gdma_cmds", out.total_gdma_cmds);
    parse_u64("cdma_cmds", out.total_cdma_cmds);
    parse_u64("ddr_bytes", out.total_ddr_bytes);
    parse_u64("interconnect_bytes", out.total_interconnect_bytes);
    parse_u64("tiu_flops", out.total_tiu_flops);
    parse_u64("cuda_kernels_launched", out.cuda_kernels_launched);
    parse_num("cuda_kernel_ms", out.cuda_kernel_ms);
    parse_u64("peak_ion_bytes", out.peak_ion_bytes);
    if (out.total_ms > 0.0) {
        out.bubble_pct = std::min(100.0, (out.bubble_ms / out.total_ms) * 100.0);
    }
    return true;
}

std::string SimTimingEngine::format_report(const SimTimingSummary& s, const std::string& lang) {
    const bool zh = (lang != "en" && lang != "EN");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    const double peak_mib = static_cast<double>(s.peak_ion_bytes) / (1024.0 * 1024.0);
    const double ddr_gb = static_cast<double>(s.total_ddr_bytes) / 1e9;
    const double gflops = static_cast<double>(s.total_tiu_flops) / 1e9;

    if (zh) {
        oss << "==================== CV84X6 仿真器性能预测报告 ====================\n"
            << "拓扑模式      : " << topo_name(s.topo)
            << " | 执行模式: " << exec_mode_name(s.exec_mode) << "\n"
            << "加速后端      : " << (s.cuda_active ? ("CUDA (" + s.cuda_gpu_name + ", " + s.cuda_mem_mode + ")")
                                                   : "CPU 多线程参考") << "\n"
            << "预测 Prefill  : " << s.predicted_prefill_tps << " t/s"
            << " (" << s.prefill_tokens << " tok / " << s.prefill_total_ms << " ms, "
            << s.prefill_launches << " launches)\n"
            << "预测 Decode   : " << s.predicted_decode_tps << " t/s"
            << " (" << s.decode_tokens << " tok / " << s.decode_total_ms << " ms, "
            << s.decode_launches << " launches)\n"
            << "耗时拆解 (ms) : TIU=" << s.tiu_ms
            << " | GDMA=" << s.gdma_ms
            << " | Interconnect=" << s.interconnect_ms
            << " | FW=" << s.fw_ms
            << " | Host=" << s.host_ms
            << " | Total=" << s.total_ms << "\n"
            << "利用率 / 气泡 : Core=" << s.core_utilization_pct << "%"
            << " | DDR_BW=" << s.ddr_bw_utilization_pct << "%"
            << " | Bubble=" << s.bubble_pct << "% (" << s.bubble_ms << " ms)\n"
            << "指令与负载    : BDC=" << s.total_bdc_cmds
            << " | GDMA=" << s.total_gdma_cmds
            << " | CDMA=" << s.total_cdma_cmds
            << " | FLOPs=" << gflops << " G | DDR=" << ddr_gb << " GB"
            << " | PeakION=" << peak_mib << " MiB\n"
            << "=================================================================\n";
    } else {
        oss << "================== CV84X6 Simulator Timing Report ==================\n"
            << "Topology      : " << topo_name(s.topo)
            << " | ExecMode: " << exec_mode_name(s.exec_mode) << "\n"
            << "Backend       : " << (s.cuda_active ? ("CUDA (" + s.cuda_gpu_name + ", " + s.cuda_mem_mode + ")")
                                                   : "Multi-threaded CPU Reference") << "\n"
            << "Pred Prefill  : " << s.predicted_prefill_tps << " t/s"
            << " (" << s.prefill_tokens << " tok / " << s.prefill_total_ms << " ms, "
            << s.prefill_launches << " launches)\n"
            << "Pred Decode   : " << s.predicted_decode_tps << " t/s"
            << " (" << s.decode_tokens << " tok / " << s.decode_total_ms << " ms, "
            << s.decode_launches << " launches)\n"
            << "Breakdown (ms): TIU=" << s.tiu_ms
            << " | GDMA=" << s.gdma_ms
            << " | Interconnect=" << s.interconnect_ms
            << " | FW=" << s.fw_ms
            << " | Host=" << s.host_ms
            << " | Total=" << s.total_ms << "\n"
            << "Utilization   : Core=" << s.core_utilization_pct << "%"
            << " | DDR_BW=" << s.ddr_bw_utilization_pct << "%"
            << " | Bubble=" << s.bubble_pct << "% (" << s.bubble_ms << " ms)\n"
            << "Workload      : BDC=" << s.total_bdc_cmds
            << " | GDMA=" << s.total_gdma_cmds
            << " | CDMA=" << s.total_cdma_cmds
            << " | FLOPs=" << gflops << " G | DDR=" << ddr_gb << " GB"
            << " | PeakION=" << peak_mib << " MiB\n"
            << "====================================================================\n";
    }
    return oss.str();
}

} // namespace cv84x6::sim
