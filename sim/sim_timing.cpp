#include "sim_timing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace cv84x6::sim {

SimTimingEngine::SimTimingEngine(const SimHwProfile& profile, const SimTopologyConfig& topo)
    : profile_(profile), topo_(topo) {
    const char* tr = std::getenv("CV84X6_SIM_TRACE_TIMING");
    trace_enabled_ = (tr && tr[0] != '\0' && std::strcmp(tr, "0") != 0);
}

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
            const uint64_t K = (d.tsk_eu_typ == Mm2EuType::NN) ? d.opd1_c : d.opd1_w;
            const uint64_t macs = M * N * K;
            out_flops = 2ULL * macs;

            const bool is_fp32 = (d.opt_opd0_prec == TiuPrec::Fp32 && d.opt_opd1_prec == TiuPrec::Fp32);
            const bool is_int8 = ((d.opt_opd0_prec == TiuPrec::Int8 || d.opt_opd0_prec == TiuPrec::Int4) &&
                                  (d.opt_opd1_prec == TiuPrec::Int8 || d.opt_opd1_prec == TiuPrec::Int4));
            double cycles = profile_.hw.tiu.estimate_mm2_cycles(
                static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                is_fp32, is_int8);
            // Respect optional JSON profile override ratio if caller tweaked bf16_macs_per_cycle
            const double peak_ratio =
                profile_.hw.tiu.mm2_bf16_peak_mac_per_cyc_core /
                std::max(1.0, profile_.bf16_macs_per_cycle);
            cycles *= peak_ratio;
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
            if (d.tsk_eu_typ == ArEuType::Copy || d.tsk_eu_typ == ArEuType::Cast) {
                const uint64_t r_b = std::max<uint64_t>(1u, sim_tiu_prec_bits(d.opt_res0_prec) / 8u);
                const uint64_t s_b = std::max<uint64_t>(1u, sim_tiu_prec_bits(d.opt_opd0_prec) / 8u);
                const double bytes = static_cast<double>(elems * std::max(r_b, s_b));
                return profile_.tiu_cmd_startup_ns + bytes / std::max(1.0, profile_.lmem_bw_gbps * std::max(0.12, c_eff));
            }
            const bool is_mac = (d.tsk_eu_typ == ArEuType::Mac);
            const bool is_fp32_or_i32 =
                (d.opt_res0_prec == TiuPrec::Fp32 || d.opt_opd0_prec == TiuPrec::Fp32 ||
                 d.opt_res0_prec == TiuPrec::Int32);
            const bool is_int8 =
                (d.opt_res0_prec == TiuPrec::Int8 && d.opt_opd0_prec == TiuPrec::Int8);
            const bool is_imm = (d.opt_opd1_const != 0u || d.tsk_opd_num <= 1u);
            double rate = profile_.ar_elems_per_cycle;
            if (is_mac) {
                // 3-input FMA (sAR::Mac) measured at 60 elems/cyc/core on silicon
                rate = profile_.ar_fp32_elems_per_cycle;
            } else if (is_fp32_or_i32) {
                // 16 lanes x 16 FP32/INT32 EUs = 256 peak; 1-input+const avoids 2-tensor LMEM port conflict
                rate = is_imm ? 192.0 : 128.0;
            } else if (is_int8) {
                // 16 lanes x 64 INT8 EUs = 1024 peak
                rate = is_imm ? 700.0 : 512.0;
            } else if (is_imm) {
                // 1-tensor+immediate BF16/INT16 vector op
                rate = profile_.ar_elems_per_cycle * 1.6;
            }
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, rate * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Sfu: {
            const auto& d = cmd.sfu;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            out_flops = 8ULL * elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.sfu_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Reduce: {
            const auto& d = cmd.reduce;
            const uint64_t elems = static_cast<uint64_t>(d.opd0_n) * d.opd0_c * d.opd0_h * d.opd0_w;
            out_flops = elems;
            const double c_eff = static_cast<double>(d.opd0_c) /
                                 static_cast<double>(align_up(d.opd0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.reduce_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Cmp: {
            const auto& d = cmd.cmp;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            out_flops = elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.ar_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::CwBc: {
            const auto& d = cmd.cw_bc;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            const uint64_t elem_b = std::max<uint64_t>(1u, sim_tiu_prec_bits(d.opt_res0_prec) / 8u);
            const double bytes = static_cast<double>(elems * elem_b);
            return profile_.tiu_cmd_startup_ns + bytes / std::max(1.0, profile_.cwbc_gbs_per_core);
        }

        default:
            return profile_.tiu_cmd_startup_ns;
    }
}

double SimTimingEngine::gdma_op_duration_ns(const SimDecodedGdma& cmd,
                                            uint32_t chip_rank,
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
    uint32_t row_bytes = 256u;
    uint32_t stride_mul = 1u;
    bool is_gather = false;
    int src_sp = 0;
    int dst_sp = 0;

    if (cmd.kind == SimGdmaKind::Tensor || cmd.kind == SimGdmaKind::Matrix) {
        const bool is_mat = (cmd.kind == SimGdmaKind::Matrix);
        const DmaFormat fmt = is_mat ? cmd.matrix.src_data_format : cmd.tensor.src_data_format;
        const uint64_t elem_bits = sim_dma_format_bits(fmt);
        const uint64_t dn = is_mat ? cmd.matrix.dst_nsize : cmd.tensor.dst_nsize;
        const uint64_t dc = is_mat ? cmd.matrix.dst_csize : cmd.tensor.dst_csize;
        const uint64_t dh = is_mat ? cmd.matrix.dst_hsize : cmd.tensor.dst_hsize;
        const uint64_t dw = is_mat ? cmd.matrix.dst_wsize : cmd.tensor.dst_wsize;
        const uint64_t sn = is_mat ? cmd.matrix.src_nsize : cmd.tensor.src_nsize;
        const uint64_t sc = is_mat ? cmd.matrix.src_csize : cmd.tensor.src_csize;
        const uint64_t sh = is_mat ? cmd.matrix.src_hsize : cmd.tensor.src_hsize;
        const uint64_t sw = is_mat ? cmd.matrix.src_wsize : cmd.tensor.src_wsize;
        const uint8_t str_en = is_mat ? cmd.matrix.stride_enable : cmd.tensor.stride_enable;
        const uint32_t sws = is_mat ? cmd.matrix.src_wstride : cmd.tensor.src_wstride;
        const uint32_t shs = is_mat ? cmd.matrix.src_hstride : cmd.tensor.src_hstride;
        const uint32_t scs = is_mat ? cmd.matrix.src_cstride : cmd.tensor.src_cstride;
        const uint32_t dws = is_mat ? cmd.matrix.dst_wstride : cmd.tensor.dst_wstride;
        const uint32_t dhs = is_mat ? cmd.matrix.dst_hstride : cmd.tensor.dst_hstride;
        const uint32_t dcs = is_mat ? cmd.matrix.dst_cstride : cmd.tensor.dst_cstride;
        const uint8_t fill_en = is_mat ? cmd.matrix.fill_constant_en : cmd.tensor.fill_constant_en;
        const uint64_t s_addr = is_mat ? cmd.matrix.src_addr : cmd.tensor.src_addr;
        const uint64_t d_addr = is_mat ? cmd.matrix.dst_addr : cmd.tensor.dst_addr;

        total_bytes = (dn * dc * dh * dw * elem_bits + 7ULL) / 8ULL;
        src_sp = fill_en ? 0 : classify_space(s_addr);
        dst_sp = classify_space(d_addr);

        // Determine true DDR-side contiguity (avoid false strided penalty on contiguous weight tiles)
        auto analyze_ddr_stride = [&](uint64_t n, uint64_t c, uint64_t h, uint64_t w,
                                      uint32_t ws, uint32_t hs, uint32_t cs) {
            if (!str_en) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(total_bytes, 65536ULL));
                stride_mul = 1u;
                return;
            }
            const uint64_t w_b = std::max<uint64_t>(1u, (w * elem_bits + 7ULL) / 8ULL);
            const bool w_contig = (ws <= 1u);
            const bool h_contig = w_contig && (h <= 1u || hs <= w);
            const bool c_contig = h_contig && (c <= 1u || cs <= h * w);
            if (c_contig && n <= 1u) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(total_bytes, 65536ULL));
                stride_mul = 1u;
            } else if (c_contig) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(c * h * w_b, 65536ULL));
                stride_mul = 1u;
            } else if (h_contig) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(h * w_b, 65536ULL));
                const uint64_t hw = std::max<uint64_t>(1u, h * w);
                stride_mul = (cs > hw) ? static_cast<uint32_t>(std::min<uint64_t>(4u, (cs + hw - 1u) / hw)) : 1u;
            } else if (w_contig) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(w_b, 65536ULL));
                const uint64_t ww = std::max<uint64_t>(1u, w);
                stride_mul = (hs > ww) ? static_cast<uint32_t>(std::min<uint64_t>(4u, (hs + ww - 1u) / ww)) : 1u;
            } else {
                row_bytes = static_cast<uint32_t>(std::max<uint64_t>(1u, elem_bits / 8u));
                stride_mul = 4u;
            }
        };

        if (src_sp == 2) {
            analyze_ddr_stride(sn, sc, sh, sw, sws, shs, scs);
        } else if (dst_sp == 2) {
            analyze_ddr_stride(dn, dc, dh, dw, dws, dhs, dcs);
        }
    } else if (cmd.kind == SimGdmaKind::General) {
        const auto& d = cmd.general;
        const uint64_t elem_bits = sim_dma_format_bits(d.src_data_format);
        total_bytes = (static_cast<uint64_t>(d.src_nsize) * d.src_csize * d.src_hsize * d.src_wsize * elem_bits + 7ULL) / 8ULL;
        row_bytes = static_cast<uint32_t>(std::min<uint64_t>(total_bytes, 65536ULL));
        stride_mul = 1u;
        src_sp = classify_space(d.src_addr);
        dst_sp = classify_space(d.dst_addr);
    } else if (cmd.kind == SimGdmaKind::Gather) {
        const auto& d = cmd.gather;
        const uint64_t elem_bits = sim_dma_format_bits(d.src_data_format);
        total_bytes = (static_cast<uint64_t>(d.dst_csize) * d.dst_hsize * d.dst_wsize * elem_bits + 7ULL) / 8ULL;
        row_bytes = static_cast<uint32_t>(std::max<uint64_t>(1u, (static_cast<uint64_t>(d.dst_wsize) * elem_bits + 7ULL) / 8ULL));
        is_gather = true;
        src_sp = classify_space(d.src_addr);
        dst_sp = classify_space(d.dst_addr);
    }

    const auto& mem = profile_.hw.mem_for_chip(chip_rank);
    const bool ddr_src = (src_sp == 2);
    const bool ddr_dst = (dst_sp == 2);
    const bool l2_touch = (src_sp == 1 || dst_sp == 1);

    if (ddr_src || ddr_dst) {
        out_uses_ddr = true;
        const uint64_t traffic_bytes = (ddr_src && ddr_dst) ? (2ULL * total_bytes) : total_bytes;
        out_ddr_bytes = traffic_bytes;
        if (l2_touch) out_l2_bytes = total_bytes;

        const uint32_t conc = std::max<uint32_t>(1u, concurrent_ddr_cores);

        // DDR <-> L2 SRAM uses measured silicon DMA_general DDR<->L2 curves
        if (l2_touch) {
            const double agg_l2_ddr = (ddr_src ? mem.ddr_to_l2_gbs : mem.l2_to_ddr_gbs) * profile_.ddr_bw_scale;
            const double per_core_bw = agg_l2_ddr / static_cast<double>(conc);
            return profile_.gdma_setup_ns + static_cast<double>(traffic_bytes) / std::max(1.0, per_core_bw);
        }

        // LPDDR5X <-> LMEM: use real silicon size-dependent 1c/2c/4c curves from hw_profile.hpp.
        // Pipelined streaming tiles >= 4 KiB keep LPDDR5X DRAM rows open across consecutive descriptors
        // across the 4 LPDDR5X channels (fixed 256 KiB streaming window, independent of core count).
        const size_t agg_bytes = static_cast<size_t>(traffic_bytes) * static_cast<size_t>(conc);
        const size_t eff_curve_bytes = (traffic_bytes >= 4096u && !is_gather && stride_mul <= 1u)
                                           ? std::max<size_t>(agg_bytes, 262144u)
                                           : agg_bytes;
        const bool is_write = (ddr_dst && !ddr_src);
        const double agg_bw = profile_.ddr_aggregate_bw_gbps(conc, chip_rank, eff_curve_bytes, is_write);
        double eff = 1.0;
        if (is_gather) {
            eff = std::clamp(mem.gdma_gather_efficiency(row_bytes) * profile_.gdma_gather_scale, 0.15, 1.0);
        } else if (stride_mul > 1u) {
            eff = std::clamp(mem.gdma_strided_efficiency(row_bytes, stride_mul) * profile_.gdma_strided_scale, 0.15, 1.0);
        }
        const double per_core_bw = std::max(0.5, (agg_bw / static_cast<double>(conc)) * eff);
        // hw_profile ddr_curves already capture DRAM startup latency for >= 4 KiB;
        // add back-to-back descriptor prefetch issue overhead (~45 ns) for pipelined streams.
        const double issue_ns = (agg_bytes < 4096u) ? (profile_.gdma_setup_ns * 0.5)
                                                    : (profile_.gdma_setup_ns * 0.20);
        return issue_ns + static_cast<double>(traffic_bytes) / per_core_bw;
    }

    if (l2_touch) {
        out_l2_bytes = total_bytes;
        return profile_.l2_sram_lat_ns + static_cast<double>(total_bytes) / std::max(1.0, mem.l2_to_l2_gbs);
    }

    // LMEM-to-LMEM internal copy
    return profile_.gdma_setup_ns * 0.5 + static_cast<double>(total_bytes) / std::max(1.0, mem.lmem_copy_gbs_core);
}

double SimTimingEngine::cdma_transfer_ns(uint64_t bytes, bool is_reduce, bool is_switch, bool is_cascade,
                                         uint32_t hops) const noexcept {
    if (bytes == 0u) return 0.0;
    const auto& ic = profile_.hw.interconnect;
    const auto& curve = is_reduce ? ic.c2c_ar_pp_us : ic.c2c_sr_pp_us;
    double us = InterconnectProfile::interp_curve_us(curve, static_cast<size_t>(bytes));
    if (is_switch) {
        us += profile_.pcie_sw_hop_lat_us;
    } else if (is_cascade && hops > 1u) {
        us += static_cast<double>(hops - 1u) * profile_.pcie_cascade_hop_lat_us;
    }
    return us * 1e3;
}

namespace {

void infer_phase_and_tokens(const std::array<const std::vector<SimDecodedBdc>*, kCoreNum>& bdc_streams,
                            uint32_t num_cores,
                            uint64_t total_tiu_flops,
                            uint64_t total_ddr_bytes,
                            SimPhaseKind& out_phase,
                            uint32_t& out_tokens,
                            uint32_t& out_max_m,
                            uint32_t& out_min_m) noexcept {
    // Classify Prefill vs Decode strictly by physical arithmetic intensity (FLOPs / DDR byte)
    // and projection MM2 M-dimension distribution (zero model-name hardcoding):
    //   - Decode (M=1..8): memory-bandwidth bound, AI < 16 FLOPs/Byte, non-transposed M <= 8
    //   - Prefill (M>=16): compute/reuse bound, projection M >= 16 (or high AI)
    uint32_t min_proj_m = UINT32_MAX;
    uint32_t max_proj_m = 0;
    uint32_t proj_mm2_count = 0;
    uint32_t large_m_count = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (!bdc_streams[c]) continue;
        for (const auto& b : *bdc_streams[c]) {
            if (b.kind == SimBdcKind::Mm2) {
                const uint32_t k_dim = (b.mm2.tsk_eu_typ == Mm2EuType::NN) ? b.mm2.opd1_c : b.mm2.opd1_w;
                // Exclude decode-transposed MM2 (res0_w == 1 where res0_c is tn, not M)
                if (b.mm2.res0_w >= 16u && k_dim >= 32u) {
                    ++proj_mm2_count;
                    min_proj_m = std::min<uint32_t>(min_proj_m, b.mm2.res0_c);
                    max_proj_m = std::max<uint32_t>(max_proj_m, b.mm2.res0_c);
                    if (b.mm2.res0_c >= 16u) ++large_m_count;
                }
            }
        }
    }
    out_max_m = max_proj_m;
    out_min_m = (min_proj_m == UINT32_MAX) ? 0u : min_proj_m;

    const double ai = (total_ddr_bytes > 0)
                          ? (static_cast<double>(total_tiu_flops) / static_cast<double>(total_ddr_bytes))
                          : 0.0;
    // Projection MM2 with M <= 16 and low AI (< 14) is Decode (M=1..8, 4-stream HC, or k<=16 Latent MoE);
    // Prefill has M >= 32 (even sparse MoE with AI >= 8) or 16 <= M < 32 with AI >= 14.
    if ((proj_mm2_count > 0 && large_m_count > 0 &&
         ((max_proj_m >= 32u && ai >= 8.0) || (max_proj_m >= 16u && ai >= 14.0))) ||
        (proj_mm2_count == 0 && ai >= 14.0)) {
        out_phase = SimPhaseKind::Prefill;
        out_tokens = std::max<uint32_t>(1u, max_proj_m);
    } else {
        out_phase = SimPhaseKind::Decode;
        out_tokens = 1u;
    }
}

} // namespace

LaunchTimingSample SimTimingEngine::simulate_single_chip_launch(
    int dev_id,
    uint32_t num_cores,
    const std::array<std::vector<SimDecodedBdc>, kCoreNum>& bdc_streams,
    const std::array<std::vector<SimDecodedGdma>, kCoreNum>& gdma_streams,
    uint32_t group_repeat) {
    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> bptrs{};
    std::array<const std::vector<SimDecodedGdma>*, kCoreNum> gptrs{};
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        bptrs[c] = &bdc_streams[c];
        gptrs[c] = &gdma_streams[c];
    }
    return simulate_single_chip_launch_ptrs(dev_id, num_cores, bptrs, gptrs, group_repeat);
}

LaunchTimingSample SimTimingEngine::simulate_single_chip_launch_ptrs(
    int dev_id,
    uint32_t num_cores,
    const std::array<const std::vector<SimDecodedBdc>*, kCoreNum>& bdc_streams,
    const std::array<const std::vector<SimDecodedGdma>*, kCoreNum>& gdma_streams,
    uint32_t group_repeat) {
    LaunchTimingSample out;
    out.dev_id = dev_id;
    out.num_cores = num_cores;
    out.chip_count = 1u;
    out.is_multi_chip = false;
    const uint32_t nc = std::min<uint32_t>(num_cores, kCoreNum);
    const uint32_t reps = std::max<uint32_t>(1u, group_repeat);
    const uint32_t chip_rank = static_cast<uint32_t>(std::max(0, dev_id));

    static const std::vector<SimDecodedBdc> kEmptyBdc;
    static const std::vector<SimDecodedGdma> kEmptyGdma;
    auto bdc_at = [&](uint32_t c) -> const std::vector<SimDecodedBdc>& {
        return bdc_streams[c] ? *bdc_streams[c] : kEmptyBdc;
    };
    auto gdma_at = [&](uint32_t c) -> const std::vector<SimDecodedGdma>& {
        return gdma_streams[c] ? *gdma_streams[c] : kEmptyGdma;
    };

    std::array<size_t, kCoreNum> bdc_pc{};
    std::array<size_t, kCoreNum> gdma_pc{};
    std::array<double, kCoreNum> t_bdc{};
    std::array<double, kCoreNum> t_gdma{};
    std::array<double, kCoreNum> active_bdc{};
    std::array<double, kCoreNum> active_gdma{};

    std::array<std::vector<double>, kCoreNum> bdc_done_ts;
    std::array<std::vector<double>, kCoreNum> gdma_done_ts;
    for (uint32_t c = 0; c < nc; ++c) {
        bdc_done_ts[c].resize(bdc_at(c).size() + 1u, 0.0);
        gdma_done_ts[c].resize(gdma_at(c).size() + 1u, 0.0);
    }

    std::array<uint32_t, 512> total_sends{};
    std::array<std::vector<double>, 512> barrier_max_ts;
    std::array<std::array<uint32_t, 512>, kCoreNum * 2u> wait_round{};

    uint64_t total_ddr_b = 0;
    uint64_t total_l2_b = 0;
    uint64_t total_flops = 0;
    uint64_t total_mm2_flops = 0;
    uint64_t total_bdc = 0;
    uint64_t total_gdma = 0;
    uint64_t total_sync = 0;

    // Determine active DDR core count (distinct from single-core utility ops)
    uint32_t active_ddr_cores = 0;
    for (uint32_t c = 0; c < nc; ++c) {
        if (gdma_at(c).size() > 2u) ++active_ddr_cores;
    }
    if (active_ddr_cores == 0u) {
        for (uint32_t c = 0; c < nc; ++c) {
            if (!gdma_at(c).empty()) ++active_ddr_cores;
        }
    }
    if (active_ddr_cores == 0u) active_ddr_cores = 1u;

    std::array<double, 8> bdc_kind_ns{};
    std::array<uint64_t, 8> bdc_kind_cnt{};
    std::array<double, 6> gdma_kind_ns{};
    std::array<uint64_t, 6> gdma_kind_cnt{};
    double mm2_weighted_m_num = 0.0;
    double mm2_weighted_m_den = 0.0;

    while (true) {
        bool progressed = false;
        bool any_active = false;

        for (uint32_t c = 0; c < nc; ++c) {
            const auto& bvec = bdc_at(c);
            const auto& gvec = gdma_at(c);
            while (bdc_pc[c] < bvec.size()) {
                any_active = true;
                const auto& b = bvec[bdc_pc[c]];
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
                    if (b.kind == SimBdcKind::Mm2) total_mm2_flops += flops;
                    const size_t ki = std::min<size_t>(7u, static_cast<size_t>(b.kind));
                    bdc_kind_ns[ki] += dur;
                    bdc_kind_cnt[ki]++;
                    if (b.kind == SimBdcKind::Mm2 && flops > 0) {
                        mm2_weighted_m_num += static_cast<double>(b.mm2.res0_c) * static_cast<double>(flops);
                        mm2_weighted_m_den += static_cast<double>(flops);
                    }
                }

                bdc_pc[c]++;
                bdc_done_ts[c][bdc_pc[c]] = t_bdc[c];
                total_bdc++;
                progressed = true;
            }

            while (gdma_pc[c] < gvec.size()) {
                any_active = true;
                const auto& g = gvec[gdma_pc[c]];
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
                    const double dur = gdma_op_duration_ns(g, chip_rank, active_ddr_cores, ddr_b, l2_b, uses_ddr);
                    t_gdma[c] = start + dur;
                    active_gdma[c] += dur;
                    total_ddr_b += ddr_b;
                    total_l2_b += l2_b;
                    const size_t gi = std::min<size_t>(5u, static_cast<size_t>(g.kind));
                    gdma_kind_ns[gi] += dur;
                    gdma_kind_cnt[gi]++;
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

    if (trace_enabled_ && (total_flops > 1000000ULL || total_ddr_b > 50000000ULL)) {
        const double inv = 1e-6 / std::max<double>(1.0, static_cast<double>(nc));
        std::fprintf(stderr,
                     "  [sim-ops] dev=%d nc=%u BDC(ms/c): mm2=%.3f(avgM=%.1f) ar=%.3f dq2=%.3f cwbc=%.3f sfu=%.3f red=%.3f cmp=%.3f | "
                     "GDMA(ms/c): ten=%.3f mat=%.3f gen=%.3f gath=%.3f | makespan=%.3f\n",
                     dev_id, nc,
                     bdc_kind_ns[1] * inv,
                     (mm2_weighted_m_den > 0.0) ? (mm2_weighted_m_num / mm2_weighted_m_den) : 0.0,
                     bdc_kind_ns[2] * inv, bdc_kind_ns[3] * inv, bdc_kind_ns[4] * inv,
                     bdc_kind_ns[5] * inv, bdc_kind_ns[6] * inv, bdc_kind_ns[7] * inv,
                     gdma_kind_ns[1] * inv, gdma_kind_ns[2] * inv, gdma_kind_ns[3] * inv,
                     gdma_kind_ns[5] * inv, makespan_ns * 1e-6);
    }

    const double avg_tiu_ns = (nc > 0) ? (sum_tiu_ns / nc) : 0.0;
    const double avg_gdma_ns = (nc > 0) ? (sum_gdma_ns / nc) : 0.0;
    const double busy_union_ns = std::min(makespan_ns, std::max(avg_tiu_ns, avg_gdma_ns));
    const double bubble_ns = std::max(0.0, makespan_ns - busy_union_ns);

    const double scale = static_cast<double>(reps);
    out.tiu_ms = (avg_tiu_ns * scale) * 1e-6;
    out.gdma_ms = (avg_gdma_ns * scale) * 1e-6;
    out.bubble_ms = (bubble_ns * scale) * 1e-6;
    // Full launch+sync RTT when host synchronized before this launch; pipelined back-to-back
    // launch_async enqueues into the MCU ring buffer while the previous launch executes (~0.5x RTT).
    bool synced = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        synced = dev_synced_since_launch_[std::min<uint32_t>(chip_rank, 3u)];
    }
    const double fw_us = profile_.fw_launch_us(nc, chip_rank, /*with_sccl=*/false);
    out.fw_ms = (synced ? fw_us : (fw_us * 0.50)) * 1e-3;

    infer_phase_and_tokens(bdc_streams, nc, total_flops, total_ddr_b,
                           out.phase, out.inferred_tokens, out.max_mm2_m, out.min_mm2_m);

    // Per-launch host serialization/dispatch overhead; per-decode-token fixed graph+sampling
    // overhead (host_dispatch_us + logits readback/argmax) is accounted once per token in summarize().
    out.host_ms = (out.phase == SimPhaseKind::Decode && total_flops > 0)
                      ? (profile_.host_per_layer_us * 1e-3)
                      : (profile_.hw.soc_host.serialize_fullnet_us * 1e-3 +
                         profile_.host_prefill_per_tok_us * static_cast<double>(out.inferred_tokens) * 1e-3);
    out.total_ms = (makespan_ns * scale) * 1e-6 + out.fw_ms + out.host_ms;
    out.bdc_cmds = total_bdc * reps;
    out.gdma_cmds = total_gdma * reps;
    out.msg_sync_barriers = total_sync * reps;
    out.ddr_bytes = total_ddr_b * reps;
    out.l2_bytes = total_l2_b * reps;
    out.tiu_flops = total_flops * reps;
    out.mm2_flops = total_mm2_flops * reps;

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
    out.is_multi_chip = true;
    const uint32_t nr = std::min<uint32_t>(chip_num, static_cast<uint32_t>(rank_bdc.size()));
    out.chip_count = nr;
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
    uint64_t total_mm2_flops = 0;
    uint64_t total_bdc = 0;
    uint64_t total_gdma = 0;
    uint64_t total_cdma = 0;
    uint64_t total_sync = 0;

    const bool is_switch_topo = (topo_.kind == SimTopoKind::QuadPcieSw);
    const bool is_cascade_topo = (topo_.kind == SimTopoKind::QuadPcieCascade);
    std::array<uint32_t, 4> cascade_round = {0u, 0u, 0u, 0u};

    auto at_send_recv = [&](uint32_t r) -> bool {
        return r < rank_cdma.size() &&
               ranks[r].cdma_pc + 1u < rank_cdma[r].size() &&
               rank_cdma[r][ranks[r].cdma_pc].kind == SimCdmaKind::Send &&
               rank_cdma[r][ranks[r].cdma_pc + 1u].kind == SimCdmaKind::Recv;
    };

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
                        if (b.kind == SimBdcKind::Mm2) total_mm2_flops += flops;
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
                        const double dur = gdma_op_duration_ns(g, r, nc, ddr_b, l2_b, uses_ddr);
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

        bool use_cascade_step = (nr == 4u && is_cascade_topo);
        if (!use_cascade_step && nr == 4u) {
            if ((cascade_round[1] % 3u) != 0u || (cascade_round[2] % 3u) != 0u) {
                use_cascade_step = true;
            } else if (at_send_recv(0u) && at_send_recv(1u)) {
                const auto& s0 = rank_cdma[0][ranks[0].cdma_pc].send;
                const auto& r0 = rank_cdma[0][ranks[0].cdma_pc + 1u].recv;
                const auto& r1 = rank_cdma[1][ranks[1].cdma_pc + 1u].recv;
                if (s0.n_elems < 4u && r0.reduce_op == CdmaReduceOp::Nop && r1.reduce_op == CdmaReduceOp::Add) {
                    use_cascade_step = true;
                }
            }
        }

        if (use_cascade_step && nr == 4u) {
            auto time_bidir_pair = [&](uint32_t a, uint32_t b) {
                const auto& sa = rank_cdma[a][ranks[a].cdma_pc].send;
                const auto& ra = rank_cdma[a][ranks[a].cdma_pc + 1u].recv;
                const auto& sb = rank_cdma[b][ranks[b].cdma_pc].send;
                const auto& rb = rank_cdma[b][ranks[b].cdma_pc + 1u].recv;
                const uint64_t ba = static_cast<uint64_t>(sa.n_elems) *
                                    std::max<uint64_t>(1u, sim_dma_format_bits(sa.src_data_format) / 8u);
                const uint64_t bb = static_cast<uint64_t>(sb.n_elems) *
                                    std::max<uint64_t>(1u, sim_dma_format_bits(sb.src_data_format) / 8u);
                const bool is_red = (ra.reduce_op != CdmaReduceOp::Nop || rb.reduce_op != CdmaReduceOp::Nop);
                const double xfer_ns = cdma_transfer_ns(std::max(ba, bb), is_red, /*is_switch=*/false,
                                                        /*is_cascade=*/true, /*hops=*/1u);
                const double start = std::max(ranks[a].t_cdma, ranks[b].t_cdma);
                ranks[a].t_cdma = start + xfer_ns;
                ranks[b].t_cdma = start + xfer_ns;
                ranks[a].active_cdma += xfer_ns;
                ranks[b].active_cdma += xfer_ns;
                ranks[a].cdma_pc += 2u;
                ranks[b].cdma_pc += 2u;
                total_cdma += 4u;
                cascade_round[a]++;
                cascade_round[b]++;
                progressed = true;
            };

            if (at_send_recv(0u) && at_send_recv(1u) && (cascade_round[1] % 3u) != 1u) {
                time_bidir_pair(0u, 1u);
            }
            if (at_send_recv(2u) && at_send_recv(3u) && (cascade_round[2] % 3u) != 1u) {
                time_bidir_pair(2u, 3u);
            }
            if (at_send_recv(1u) && at_send_recv(2u) &&
                (cascade_round[1] % 3u) == 1u && (cascade_round[2] % 3u) == 1u) {
                time_bidir_pair(1u, 2u);
            }
        } else {
            // Synchronized cross-chip CDMA Send+Recv rendezvous across all ranks (Dual C2C or 4-chip Switch Ring)
            bool all_cdma_ready = (rank_cdma.size() >= nr);
            for (uint32_t r = 0; r < nr && all_cdma_ready; ++r) {
                if (!at_send_recv(r)) all_cdma_ready = false;
            }
            if (all_cdma_ready) {
                double rendezvous_start = 0.0;
                uint64_t max_bytes = 0;
                bool any_reduce = false;
                for (uint32_t r = 0; r < nr; ++r) {
                    rendezvous_start = std::max(rendezvous_start, ranks[r].t_cdma);
                    const auto& s = rank_cdma[r][ranks[r].cdma_pc].send;
                    const auto& rc = rank_cdma[r][ranks[r].cdma_pc + 1u].recv;
                    const uint64_t elem_b = std::max<uint64_t>(1u, sim_dma_format_bits(s.src_data_format) / 8u);
                    max_bytes = std::max(max_bytes, static_cast<uint64_t>(s.n_elems) * elem_b);
                    if (rc.reduce_op != CdmaReduceOp::Nop) any_reduce = true;
                }
                const double xfer_ns = cdma_transfer_ns(max_bytes, any_reduce, is_switch_topo, is_cascade_topo, 1u);
                for (uint32_t r = 0; r < nr; ++r) {
                    ranks[r].t_cdma = rendezvous_start + xfer_ns;
                    ranks[r].active_cdma += xfer_ns;
                    ranks[r].cdma_pc += 2u;
                    total_cdma += 2u;
                }
                progressed = true;
            }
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

    // Worst-case rank launch RTT (EP + SCCL rendezvous)
    double max_fw_us = 0.0;
    for (uint32_t r = 0; r < nr; ++r) {
        max_fw_us = std::max(max_fw_us, profile_.fw_launch_us(nc, r, /*with_sccl=*/true));
    }
    out.fw_ms = max_fw_us * 1e-3;

    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> r0_ptrs{};
    for (uint32_t c = 0; c < kCoreNum; ++c) r0_ptrs[c] = &rank_bdc[0][c];
    infer_phase_and_tokens(r0_ptrs, nc, total_flops / nr, total_ddr_b / nr,
                           out.phase, out.inferred_tokens, out.max_mm2_m, out.min_mm2_m);

    out.host_ms = (out.phase == SimPhaseKind::Decode && total_flops > 0)
                      ? (profile_.host_per_layer_us * 1e-3)
                      : (profile_.hw.soc_host.serialize_fullnet_us * 1e-3 +
                         profile_.host_prefill_per_tok_us * static_cast<double>(out.inferred_tokens) * 1e-3);
    out.total_ms = makespan_ns * 1e-6 + out.fw_ms + out.host_ms;
    out.bdc_cmds = total_bdc;
    out.gdma_cmds = total_gdma;
    out.cdma_cmds = total_cdma;
    out.msg_sync_barriers = total_sync;
    out.ddr_bytes = total_ddr_b;
    out.l2_bytes = total_l2_b;
    out.tiu_flops = total_flops;
    out.mm2_flops = total_mm2_flops;

    return out;
}

double SimTimingEngine::record_interconnect_transfer(int src_dev, int dst_dev, uint64_t bytes,
                                                     bool is_direct_mmap, bool is_allreduce,
                                                     uint32_t concurrent_flows) {
    if (bytes == 0 || src_dev == dst_dev) return 0.0;
    const uint32_t flows = std::max<uint32_t>(1u, concurrent_flows);
    double dur_us = 0.0;

    std::lock_guard<std::mutex> lk(mu_);
    const auto& ic = profile_.hw.interconnect;

    if (topo_.kind == SimTopoKind::DualC2c && !is_direct_mmap) {
        dur_us = is_allreduce
                     ? ic.estimate_c2c_allreduce_us(static_cast<size_t>(bytes), true)
                     : ic.estimate_c2c_p2p_us(static_cast<size_t>(bytes),
                                              static_cast<uint32_t>(std::max(0, src_dev)),
                                              static_cast<uint32_t>(std::max(0, dst_dev)),
                                              flows, true);
    } else if (topo_.kind == SimTopoKind::QuadPcieSw) {
        if (is_allreduce) {
            dur_us = ic.estimate_host_allreduce_us(static_cast<size_t>(bytes), false);
        } else {
            dur_us = ic.estimate_c2c_p2p_us(static_cast<size_t>(bytes),
                                            static_cast<uint32_t>(std::max(0, src_dev)),
                                            static_cast<uint32_t>(std::max(0, dst_dev)),
                                            flows, true);
            // PCIe host-mediated copy fallback is slower than raw C2C P2P
            if (!is_direct_mmap) {
                const double host_copy_us = InterconnectProfile::interp_curve_us(
                    ic.host_staging_copy_us, static_cast<size_t>(bytes));
                const double eff_rc_bw = std::max(1.0, ic.rc_shared_host_bw_gbs * 0.85);
                const double rc_scale = (flows > 1u)
                                            ? std::max(1.0, (static_cast<double>(flows) * ic.switch_per_ep_host_dma_gbs) /
                                                                eff_rc_bw)
                                            : 1.0;
                dur_us = std::max(dur_us, host_copy_us * rc_scale + ic.switch_hop_overhead_us);
            }
        }
        const double dur_ns = dur_us * 1e3;
        const int s_idx = std::clamp(src_dev, 0, 3);
        const int d_idx = std::clamp(dst_dev, 0, 3);
        const double start = std::max({ep_link_clock_ns_[s_idx], ep_link_clock_ns_[d_idx], switch_fabric_clock_ns_});
        const double finish = start + dur_ns;
        ep_link_clock_ns_[s_idx] = finish;
        ep_link_clock_ns_[d_idx] = finish;
        switch_fabric_clock_ns_ = start + dur_ns / static_cast<double>(flows);
    } else if (topo_.kind == SimTopoKind::QuadPcieCascade) {
        const int lo = std::clamp(std::min(src_dev, dst_dev), 0, 3);
        const int hi = std::clamp(std::max(src_dev, dst_dev), 0, 3);
        const int hops = std::max(1, hi - lo);
        if (is_allreduce) {
            dur_us = ic.estimate_host_allreduce_us(static_cast<size_t>(bytes), false);
        } else {
            const double host_copy_us = InterconnectProfile::interp_curve_us(
                ic.host_staging_copy_us, static_cast<size_t>(bytes));
            const double hop_extra_us = static_cast<double>(hops - 1) * ic.cascade_per_hop_lat_us * 4.0;
            const double cong = (flows > 1u) ? (static_cast<double>(flows) / ic.cascade_multi_flow_eff) : 1.0;
            dur_us = (host_copy_us + hop_extra_us) * cong;
        }
        const double dur_ns = dur_us * 1e3;
        double bottleneck_start = 0.0;
        for (int k = lo; k < hi && k < 3; ++k) {
            bottleneck_start = std::max(bottleneck_start, cascade_link_clock_ns_[k]);
        }
        const double finish = bottleneck_start + dur_ns;
        for (int k = lo; k < hi && k < 3; ++k) {
            cascade_link_clock_ns_[k] = finish;
        }
    } else if (is_direct_mmap) {
        dur_us = InterconnectProfile::interp_curve_us(
            is_allreduce ? ic.direct_mmap_ar_us : ic.direct_mmap_copy_us,
            static_cast<size_t>(bytes));
    } else {
        dur_us = InterconnectProfile::interp_curve_us(
            is_allreduce ? ic.host_staging_ar_us : ic.host_staging_copy_us,
            static_cast<size_t>(bytes));
    }

    const double dur_ms = dur_us * 1e-3;
    extra_interconnect_ms_ += dur_ms;
    extra_interconnect_bytes_ += bytes;
    return dur_ms;
}

void SimTimingEngine::observe_host_transfer(int dev_id, SimHostXferKind kind, uint64_t bytes) {
    if (bytes == 0u) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!has_any_launch_) return; // Ignore model weight loading before first inference launch

    const uint32_t d = static_cast<uint32_t>(std::clamp(dev_id, 0, 3));
    const auto& host_p = profile_.hw.host_for_chip(d);
    double xfer_us = 0.0;
    switch (kind) {
        case SimHostXferKind::S2D:
            xfer_us = InterconnectProfile::interp_curve_us(host_p.dma_s2d_us, static_cast<size_t>(bytes));
            break;
        case SimHostXferKind::D2S:
            xfer_us = InterconnectProfile::interp_curve_us(host_p.dma_d2s_us, static_cast<size_t>(bytes));
            break;
        case SimHostXferKind::Flush:
            xfer_us = host_p.supports_mmap
                          ? InterconnectProfile::interp_curve_us(host_p.mmap_s2d_us, static_cast<size_t>(bytes))
                          : 0.0;
            break;
        case SimHostXferKind::Invalidate:
            xfer_us = host_p.supports_mmap
                          ? InterconnectProfile::interp_curve_us(host_p.mmap_d2s_us, static_cast<size_t>(bytes))
                          : 0.0;
            break;
    }

    const double xfer_ms = xfer_us * 1e-3;
    if (trace_enabled_ && bytes >= 4096u) {
        const char* kn = (kind == SimHostXferKind::S2D) ? "S2D"
                         : (kind == SimHostXferKind::D2S) ? "D2S"
                         : (kind == SimHostXferKind::Flush) ? "FLUSH" : "INV";
        std::fprintf(stderr, "  [sim-xfer] dev=%d kind=%s bytes=%llu phase=%s xfer_ms=%.3f\n",
                     dev_id, kn, static_cast<unsigned long long>(bytes),
                     last_phase_ == SimPhaseKind::Prefill ? "PP" : "TG", xfer_ms);
    }
    if (recent_xfers_.size() >= 16u) recent_xfers_.erase(recent_xfers_.begin());
    recent_xfers_.push_back(HostXferEvent{dev_id, kind, bytes, dev_clock_ms_[d]});

    if (kind == SimHostXferKind::S2D) {
        last_s2d_bytes_[d] = bytes;
    } else if (kind == SimHostXferKind::D2S && topo_.num_devices() > 1u &&
               matched_tp_sibling_ever_ && !saw_pp_handoff_) {
        // Track concurrent D2S across ranks for HostStaging AllReduce (thread-safe bitmask)
        bool placed = false;
        for (auto& slot : pending_host_ar_) {
            if (slot.bytes == bytes && slot.s2d_mask == 0u) {
                slot.d2s_mask |= (1u << d);
                placed = true;
                break;
            }
        }
        if (!placed) {
            for (auto& slot : pending_host_ar_) {
                if (slot.bytes == 0u) {
                    slot.bytes = bytes;
                    slot.d2s_mask = (1u << d);
                    slot.s2d_mask = 0u;
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                pending_host_ar_[0] = PendingHostAr{bytes, (1u << d), 0u};
            }
        }
    }

    // Detect cross-device handoff (PP) or Host AllReduce (TP C2C=0) from exact DeviceLink protocol:
    //   1) DirectMmapDma AllReduce (<=2MiB or >2MiB tiled): D2S(p, B) ... FLUSH(m, B) -> S2D(p, B)
    //   2) HostStaging AllReduce (N>=2, pure EP / FORCE_HOST_XFER=1): N x D2S(r, B) -> N x S2D(r, B)
    //   3) DirectMmapDma PP Copy (SoC->EP): INV(src, B) -> S2D(dst, B)
    //   4) DirectMmapDma PP Copy (EP->SoC): D2S(src, B) -> FLUSH(dst, B)
    //   5) HostStaging PP Copy: D2S(src, B) -> S2D(dst, B)
    if (topo_.num_devices() > 1u && (kind == SimHostXferKind::S2D || kind == SimHostXferKind::Flush) &&
        recent_xfers_.size() >= 2u) {
        const auto& ic = profile_.hw.interconnect;
        bool handled = false;

        if (kind == SimHostXferKind::S2D) {
            // Check Case 1: DirectMmapDma AllReduce: D2S(dev, B) -> ... -> FLUSH(m!=dev, B) -> S2D(dev, B)
            int flush_idx = -1;
            int flush_src = -1;
            int d2s_idx = -1;
            for (int idx = static_cast<int>(recent_xfers_.size()) - 2; idx >= 0; --idx) {
                const auto& ev = recent_xfers_[static_cast<size_t>(idx)];
                if (ev.bytes != bytes) continue;
                if (ev.kind == SimHostXferKind::Flush && ev.dev_id != dev_id && flush_idx < 0) {
                    flush_idx = idx;
                    flush_src = ev.dev_id;
                } else if (ev.kind == SimHostXferKind::D2S && ev.dev_id == dev_id && d2s_idx < 0) {
                    if (flush_idx >= 0) d2s_idx = idx;
                }
            }

            if (flush_src >= 0 && d2s_idx >= 0 && d2s_idx < flush_idx && (flush_idx - d2s_idx) <= 2) {
                // DirectMmapDma AllReduce tile/payload of `bytes`: uses calibrated silicon direct_mmap_ar_us,
                // adjusted for 4-core ARM A55 parallel NEON (ar_pool, ~1.6x over 1-core NEON for >= 64 KiB),
                // plus per-barrier host multi-device sync wakeup overhead (~48 us for non-continuation tiles).
                const uint32_t src_d = static_cast<uint32_t>(std::clamp(flush_src, 0, 3));
                const bool is_continuation_tile = (bytes < 2097152u && last_ar_total_bytes_ == 2097152u);
                const double sync_extra_us = is_continuation_tile ? 0.0 : 48.0;
                double base_us = InterconnectProfile::interp_curve_us(
                    ic.direct_mmap_ar_us, static_cast<size_t>(bytes));
                if (bytes >= 65536u) {
                    const double neon_1t_us = (static_cast<double>(bytes) * 3.0) /
                                              (std::max(0.5, profile_.host_bf16_reduce_gbps) * 1000.0);
                    base_us = std::max(base_us * 0.80, base_us - 0.15 * neon_1t_us);
                }
                const double link_us = base_us + sync_extra_us;
                const double link_ms = link_us * 1e-3;
                saw_tp_ar_ = true;
                saw_pp_handoff_ = false;
                double producer_ready_ms = std::max(dev_clock_ms_[src_d], dev_clock_ms_[d]);
                if (is_continuation_tile && last_ar_producer_ms_ > 0.0) {
                    producer_ready_ms = last_ar_producer_ms_;
                } else if (last_phase_ == SimPhaseKind::Prefill && !tp_pair_done_fifo_.empty()) {
                    producer_ready_ms = tp_pair_done_fifo_.front();
                    tp_pair_done_fifo_.pop_front();
                }
                last_ar_total_bytes_ = bytes;
                last_ar_producer_ms_ = producer_ready_ms;
                const double start = std::max(xfer_bus_clock_ms_, producer_ready_ms);
                const double done = start + link_ms;
                xfer_bus_clock_ms_ = done;
                if (last_phase_ == SimPhaseKind::Prefill) {
                    // tp_exec.cpp 2-chunk double-buffered async AR:
                    //   slot 0 (Chunk 0) overlaps Chunk 1 compute; slot 1 (Chunk 1) gates next sub-layer.
                    const uint32_t cur_slot = is_continuation_tile ? (tp_ar_slot_idx_ ^ 1u) : tp_ar_slot_idx_;
                    tp_ar_slot_done_ms_[cur_slot] = done;
                    const double gate = (cur_slot == 1u)
                                            ? std::max(tp_ar_slot_done_ms_[0], done)
                                            : tp_ar_slot_done_ms_[1];
                    if (!is_continuation_tile) {
                        tp_ar_slot_idx_ ^= 1u;
                    }
                    dev_input_ready_ms_[d] = std::max(dev_input_ready_ms_[d], gate);
                    dev_input_ready_ms_[src_d] = std::max(dev_input_ready_ms_[src_d], gate);
                    prefill_interconnect_ms_ += link_ms;
                    pp_xfer_intervals_.emplace_back(start, done);
                } else {
                    dev_input_ready_ms_[d] = std::max(dev_input_ready_ms_[d], done);
                    dev_input_ready_ms_[src_d] = std::max(dev_input_ready_ms_[src_d], done);
                    decode_interconnect_ms_ += link_ms;
                    tg_xfer_intervals_.emplace_back(start, done);
                }
                extra_interconnect_ms_ += link_ms;
                extra_interconnect_bytes_ += bytes;
                handled = true;
            }

            // Check Case 2: HostStaging AllReduce (thread-safe bitmask across N ranks for chunked tiles)
            if (!handled && matched_tp_sibling_ever_ && !saw_pp_handoff_) {
                const uint32_t n_devs_u = static_cast<uint32_t>(std::min<size_t>(4u, topo_.num_devices()));
                const uint32_t all_mask = (1u << n_devs_u) - 1u;
                for (auto& slot : pending_host_ar_) {
                    if (slot.bytes == bytes && (slot.d2s_mask & all_mask) == all_mask) {
                        slot.s2d_mask |= (1u << d);
                        handled = true;
                        if ((slot.s2d_mask & all_mask) == all_mask) {
                            const double scale_n = (n_devs_u > 2u) ? (static_cast<double>(n_devs_u) / 2.0) : 1.0;
                            const bool is_cont = (bytes < 1048576u && last_ar_total_bytes_ == 1048576u);
                            const double sync_extra_us = is_cont ? 0.0 : 48.0;
                            const double link_us =
                                InterconnectProfile::interp_curve_us(ic.host_staging_ar_us, static_cast<size_t>(bytes)) *
                                    scale_n +
                                sync_extra_us;
                            const double link_ms = link_us * 1e-3;
                            saw_tp_ar_ = true;
                            saw_pp_handoff_ = false;
                            double producer_ready_ms = 0.0;
                            for (uint32_t r = 0; r < n_devs_u; ++r) {
                                producer_ready_ms = std::max(producer_ready_ms, dev_clock_ms_[r]);
                            }
                            if (is_cont && last_ar_producer_ms_ > 0.0) {
                                producer_ready_ms = last_ar_producer_ms_;
                            } else if (last_phase_ == SimPhaseKind::Prefill && !tp_pair_done_fifo_.empty()) {
                                producer_ready_ms = tp_pair_done_fifo_.front();
                                tp_pair_done_fifo_.pop_front();
                            }
                            last_ar_total_bytes_ = bytes;
                            last_ar_producer_ms_ = producer_ready_ms;
                            const double start = std::max(xfer_bus_clock_ms_, producer_ready_ms);
                            const double done = start + link_ms;
                            xfer_bus_clock_ms_ = done;
                            if (last_phase_ == SimPhaseKind::Prefill) {
                                if (!is_cont) {
                                    tp_ar_slot_idx_ ^= 1u;
                                }
                                tp_ar_slot_done_ms_[tp_ar_slot_idx_] = done;
                                const double gate = (tp_ar_slot_idx_ == 1u)
                                                        ? std::max(tp_ar_slot_done_ms_[0], done)
                                                        : tp_ar_slot_done_ms_[1];
                                for (uint32_t r = 0; r < n_devs_u; ++r) {
                                    dev_input_ready_ms_[r] = std::max(dev_input_ready_ms_[r], gate);
                                }
                                prefill_interconnect_ms_ += link_ms;
                                pp_xfer_intervals_.emplace_back(start, done);
                            } else {
                                for (uint32_t r = 0; r < n_devs_u; ++r) {
                                    dev_input_ready_ms_[r] = std::max(dev_input_ready_ms_[r], done);
                                }
                                decode_interconnect_ms_ += link_ms;
                                tg_xfer_intervals_.emplace_back(start, done);
                            }
                            extra_interconnect_ms_ += link_ms;
                            extra_interconnect_bytes_ += bytes;
                            slot = PendingHostAr{};
                        }
                        break;
                    }
                }
            }

            // Check Cases 3 & 5: PP Copy (INV(src, B) -> S2D(dst, B) or D2S(src, B) -> S2D(dst, B))
            if (!handled) {
                for (int idx = static_cast<int>(recent_xfers_.size()) - 2; idx >= 0; --idx) {
                    const auto& prev = recent_xfers_[static_cast<size_t>(idx)];
                    if (prev.bytes == bytes && prev.dev_id != dev_id &&
                        (prev.kind == SimHostXferKind::D2S || prev.kind == SimHostXferKind::Invalidate)) {
                        const uint32_t src_d = static_cast<uint32_t>(std::clamp(prev.dev_id, 0, 3));
                        const bool is_direct = (prev.kind == SimHostXferKind::Invalidate);
                        const double link_us = InterconnectProfile::interp_curve_us(
                            is_direct ? ic.direct_mmap_copy_us : ic.host_staging_copy_us,
                            static_cast<size_t>(bytes));
                        const double link_ms = link_us * 1e-3;
                        double producer_ready_ms = dev_clock_ms_[src_d];
                        // Only classify as PP handoff when src_d has actually executed a compute launch
                        // (excludes initial input broadcast before the first launch on TP ranks).
                        const bool src_ran_compute = (dev_launch_seq_[src_d] > 0 && dev_last_flops_[src_d] > 0);
                        if (!saw_tp_ar_ && src_ran_compute) {
                            saw_pp_handoff_ = true;
                            if (!dev_pp_done_fifo_[src_d].empty()) {
                                producer_ready_ms = dev_pp_done_fifo_[src_d].front();
                                dev_pp_done_fifo_[src_d].pop_front();
                            }
                        }
                        const double start = std::max(xfer_bus_clock_ms_, producer_ready_ms);
                        const double done = start + link_ms;
                        xfer_bus_clock_ms_ = done;
                        if (!saw_tp_ar_ && src_ran_compute) {
                            dev_input_ready_fifo_[d].push_back(done);
                        }
                        extra_interconnect_ms_ += link_ms;
                        extra_interconnect_bytes_ += bytes;
                        if (last_phase_ == SimPhaseKind::Prefill) {
                            prefill_interconnect_ms_ += link_ms;
                            pp_xfer_intervals_.emplace_back(start, done);
                        } else {
                            decode_interconnect_ms_ += link_ms;
                            tg_xfer_intervals_.emplace_back(start, done);
                        }
                        handled = true;
                        break;
                    }
                }
            }
        } else if (kind == SimHostXferKind::Flush && !saw_tp_ar_) {
            // Check Case 4: DirectMmapDma PP Copy (EP->SoC): D2S(src!=dev, B) -> FLUSH(dst=dev, B)
            const auto& prev = recent_xfers_[recent_xfers_.size() - 2u];
            if (prev.bytes == bytes && prev.dev_id != dev_id && prev.kind == SimHostXferKind::D2S) {
                const uint32_t src_d = static_cast<uint32_t>(std::clamp(prev.dev_id, 0, 3));
                const double link_us = InterconnectProfile::interp_curve_us(
                    ic.direct_mmap_copy_us, static_cast<size_t>(bytes));
                const double link_ms = link_us * 1e-3;
                saw_pp_handoff_ = true;
                double producer_ready_ms = dev_clock_ms_[src_d];
                if (!dev_pp_done_fifo_[src_d].empty()) {
                    producer_ready_ms = dev_pp_done_fifo_[src_d].front();
                    dev_pp_done_fifo_[src_d].pop_front();
                }
                const double start = std::max(xfer_bus_clock_ms_, producer_ready_ms);
                const double done = start + link_ms;
                xfer_bus_clock_ms_ = done;
                dev_input_ready_fifo_[d].push_back(done);
                extra_interconnect_ms_ += link_ms;
                extra_interconnect_bytes_ += bytes;
                if (last_phase_ == SimPhaseKind::Prefill) {
                    prefill_interconnect_ms_ += link_ms;
                    pp_xfer_intervals_.emplace_back(start, done);
                } else {
                    decode_interconnect_ms_ += link_ms;
                    tg_xfer_intervals_.emplace_back(start, done);
                }
            }
        }
    } else if ((kind == SimHostXferKind::D2S ||
                (kind == SimHostXferKind::Invalidate && host_p.supports_mmap)) &&
               bytes >= 100000u && bytes <= 4ULL * 1024ULL * 1024ULL &&
               bytes != last_s2d_bytes_[d] && bytes != 131072u) {
        // Genuine logits readback (exclude 128 KiB JIT command-buffer uploads and S2D-mirrored buffers).
        // Record size/device once; per-decode-token readback + ARM A55 argmax is applied cleanly in summarize().
        if (bytes > observed_logits_bytes_) {
            observed_logits_bytes_ = bytes;
            observed_logits_dev_ = dev_id;
        }
    }
}

void SimTimingEngine::notify_device_sync(int dev_id) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t d = static_cast<uint32_t>(std::clamp(dev_id, 0, 3));
    dev_synced_since_launch_[d] = true;
}

void SimTimingEngine::commit_sample(const LaunchTimingSample& sample_in) {
    std::lock_guard<std::mutex> lk(mu_);
    LaunchTimingSample sample = sample_in;
    has_any_launch_ = true;
    last_phase_ = sample.phase;

    const size_t n_devs = std::min<size_t>(4u, std::max<size_t>(1u, topo_.num_devices()));
    if (sample.is_multi_chip) {
        for (size_t r = 0; r < n_devs; ++r) dev_synced_since_launch_[r] = false;
    } else {
        dev_synced_since_launch_[static_cast<uint32_t>(std::clamp(sample.dev_id, 0, 3))] = false;
    }
    if (sample.is_multi_chip) {
        double t_start = 0.0;
        for (size_t r = 0; r < n_devs; ++r) {
            t_start = std::max(t_start, std::max(dev_clock_ms_[r], dev_input_ready_ms_[r]));
            dev_pp_done_fifo_[r].clear();
            dev_input_ready_fifo_[r].clear();
        }
        sample.start_ms = t_start;
        sample.end_ms = t_start + sample.total_ms;
        for (size_t r = 0; r < n_devs; ++r) {
            dev_clock_ms_[r] = sample.end_ms;
            dev_input_ready_ms_[r] = sample.end_ms;
        }
    } else {
        const uint32_t d = static_cast<uint32_t>(std::clamp(sample.dev_id, 0, 3));
        // In PP mode (saw_pp_handoff_ && !saw_tp_ar_), autoregressive Decode is strictly causal across
        // stages (stage d waits for stage d-1; token t+1 on stage 0 waits for token t on final stage).
        if (n_devs > 1u && saw_pp_handoff_ && !saw_tp_ar_) {
            if (d == 0u && (sample.phase == SimPhaseKind::Decode || sample.tiu_flops == 0)) {
                double max_other = dev_clock_ms_[0];
                for (size_t r = 1; r < n_devs; ++r) {
                    max_other = std::max(max_other, dev_clock_ms_[r]);
                }
                dev_clock_ms_[0] = max_other;
                if (sample.tiu_flops == 0) {
                    for (size_t r = 0; r < n_devs; ++r) {
                        dev_pp_done_fifo_[r].clear();
                        dev_input_ready_fifo_[r].clear();
                    }
                }
            }
        }
        double ready_ms = dev_input_ready_ms_[d];
        if (sample.tiu_flops > 0 && !dev_input_ready_fifo_[d].empty()) {
            ready_ms = std::max(ready_ms, dev_input_ready_fifo_[d].front());
            dev_input_ready_fifo_[d].pop_front();
        }
        if (n_devs > 1u && saw_pp_handoff_ && !saw_tp_ar_ &&
            sample.phase == SimPhaseKind::Decode && sample.tiu_flops > 0 && d > 0u) {
            ready_ms = std::max(ready_ms, dev_clock_ms_[d - 1u]);
        }
        double t_start = std::max(dev_clock_ms_[d], ready_ms);
        // Race-free sibling sync for C2C=0 TP: when rank d launches the exact same synchronous TP
        // step (matching seq, ddr_bytes, tiu_flops) as a peer rank that just launched, share the
        // peer's exact t_start so interleaved background AR tiles never artificially serialize ranks.
        const uint64_t next_seq = dev_launch_seq_[d] + 1u;
        bool matched_tp_sibling = false;
        if (n_devs > 1u && !saw_pp_handoff_ && sample.tiu_flops > 0) {
            for (size_t r = 0; r < n_devs; ++r) {
                if (r == d) continue;
                if (dev_launch_seq_[r] == next_seq &&
                    dev_last_ddr_[r] == sample.ddr_bytes &&
                    dev_last_flops_[r] == sample.tiu_flops &&
                    std::abs(dev_last_start_ms_[r] - t_start) <= 5.0) {
                    matched_tp_sibling = true;
                    matched_tp_sibling_ever_ = true;
                    t_start = std::max(dev_clock_ms_[d], dev_last_start_ms_[r]);
                    break;
                }
            }
        }
        sample.start_ms = t_start;
        sample.end_ms = t_start + sample.total_ms;
        dev_clock_ms_[d] = sample.end_ms;
        dev_launch_seq_[d] = next_seq;
        dev_last_start_ms_[d] = t_start;
        dev_last_ddr_[d] = sample.ddr_bytes;
        dev_last_flops_[d] = sample.tiu_flops;
        if (n_devs > 1u && sample.tiu_flops > 0) {
            if (matched_tp_sibling && sample.phase == SimPhaseKind::Prefill) {
                bool all_at_seq = true;
                double pair_done = sample.end_ms;
                for (size_t r = 0; r < n_devs; ++r) {
                    if (dev_launch_seq_[r] < next_seq) { all_at_seq = false; break; }
                    pair_done = std::max(pair_done, dev_clock_ms_[r]);
                }
                if (all_at_seq) {
                    if (tp_pair_done_fifo_.size() >= 2u) tp_pair_done_fifo_.pop_front();
                    tp_pair_done_fifo_.push_back(pair_done);
                }
            }
            if (sample.phase == SimPhaseKind::Prefill) {
                dev_pp_done_fifo_[d].push_back(sample.end_ms);
            }
        } else if (sample.tiu_flops == 0) {
            tp_pair_done_fifo_.clear();
            tp_ar_slot_done_ms_.fill(0.0);
            tp_ar_slot_idx_ = 0;
            last_ar_total_bytes_ = 0;
        }
    }

    if (trace_enabled_) {
        std::fprintf(stderr,
                     "[sim-trace] #%zu dev=%d nc=%u mc=%d phase=%s tok=%u m=[%u..%u] "
                     "tiu=%.3f gdma=%.3f ic=%.3f fw=%.3f host=%.3f tot=%.3f [%.3f..%.3f] "
                     "ddr=%.2fMB gflop=%.2f bdc=%llu gdma_c=%llu cdma_c=%llu\n",
                     samples_.size(), sample.dev_id, sample.num_cores,
                     sample.is_multi_chip ? 1 : 0,
                     sample.phase == SimPhaseKind::Prefill ? "PP" : "TG",
                     sample.inferred_tokens, sample.min_mm2_m, sample.max_mm2_m,
                     sample.tiu_ms, sample.gdma_ms, sample.interconnect_ms,
                     sample.fw_ms, sample.host_ms, sample.total_ms,
                     sample.start_ms, sample.end_ms,
                     static_cast<double>(sample.ddr_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(sample.tiu_flops) * 1e-9,
                     static_cast<unsigned long long>(sample.bdc_cmds),
                     static_cast<unsigned long long>(sample.gdma_cmds),
                     static_cast<unsigned long long>(sample.cdma_cmds));
    }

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
    dev_clock_ms_.fill(0.0);
    dev_input_ready_ms_.fill(0.0);
    for (auto& q : dev_pp_done_fifo_) q.clear();
    for (auto& q : dev_input_ready_fifo_) q.clear();
    dev_launch_seq_.fill(0);
    dev_last_start_ms_.fill(0.0);
    dev_last_ddr_.fill(0);
    dev_last_flops_.fill(0);
    dev_synced_since_launch_.fill(true);
    tp_pair_done_fifo_.clear();
    tp_ar_slot_done_ms_.fill(0.0);
    tp_ar_slot_idx_ = 0;
    last_ar_total_bytes_ = 0;
    last_ar_producer_ms_ = 0.0;
    last_s2d_bytes_.fill(0);
    xfer_bus_clock_ms_ = 0.0;
    has_any_launch_ = false;
    saw_pp_handoff_ = false;
    saw_tp_ar_ = false;
    matched_tp_sibling_ever_ = false;
    pending_host_ar_.fill(PendingHostAr{});
    last_phase_ = SimPhaseKind::Decode;
    recent_xfers_.clear();
    pp_xfer_intervals_.clear();
    tg_xfer_intervals_.clear();
    observed_logits_bytes_ = 0;
    observed_logits_dev_ = 0;
    prefill_host_xfer_ms_ = 0.0;
    decode_host_xfer_ms_ = 0.0;
    prefill_interconnect_ms_ = 0.0;
    decode_interconnect_ms_ = 0.0;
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

    // Identify median full-step decode DDR footprint so zero-FLOP KV-clear launches and
    // trailing Prefill lm_head launches are never miscounted as full Decode tokens.
    std::vector<uint64_t> nz_dec_ddr;
    for (const auto& smp : samples_) {
        if (smp.phase == SimPhaseKind::Decode && smp.tiu_flops > 0 && smp.ddr_bytes > 0) {
            nz_dec_ddr.push_back(smp.ddr_bytes);
        }
    }
    uint64_t max_dec_ddr = 0;
    if (!nz_dec_ddr.empty()) {
        std::sort(nz_dec_ddr.begin(), nz_dec_ddr.end());
        max_dec_ddr = nz_dec_ddr.back();
    }

    // Compute interval-union wall times per phase so multi-device overlapped PP/TP launches
    // contribute their true overlapped makespan rather than summing all chips serially.
    std::vector<std::pair<double, double>> pp_intervals;
    std::vector<std::pair<double, double>> tg_intervals;
    std::vector<std::pair<double, double>> all_intervals;

    uint64_t prefill_mm2_flops = 0;
    uint64_t decode_mm2_flops = 0;
    uint64_t tail_head_mm2_flops = 0;
    uint64_t tail_head_steps = 0;
    uint64_t prefill_max_tokens_per_launch = 0;
    std::vector<const LaunchTimingSample*> dev0_decode_samples;
    std::vector<const LaunchTimingSample*> all_decode_samples;
    bool prev_was_prefill = false;
    double prev_prefill_end_ms = -1.0;

    for (size_t idx = 0; idx < samples_.size(); ++idx) {
        const auto& smp = samples_[idx];
        s.total_launches++;
        s.tiu_ms += smp.tiu_ms;
        s.gdma_ms += smp.gdma_ms;
        s.interconnect_ms += smp.interconnect_ms;
        s.fw_ms += smp.fw_ms;
        s.host_ms += smp.host_ms;
        s.bubble_ms += smp.bubble_ms;
        s.total_bdc_cmds += smp.bdc_cmds;
        s.total_gdma_cmds += smp.gdma_cmds;
        s.total_cdma_cmds += smp.cdma_cmds;
        s.total_ddr_bytes += smp.ddr_bytes;
        s.total_tiu_flops += smp.tiu_flops;

        const bool has_span = (smp.end_ms > smp.start_ms);
        if (has_span) {
            all_intervals.emplace_back(smp.start_ms, smp.end_ms);
        }

        // Skip zero-FLOP utility launches (e.g. KV-cache zeroing: both tiu_flops==0 and tiu_ms==0)
        // and reset the Prefill boundary so subsequent Decode launches are never swallowed as tail_head.
        if (smp.tiu_flops == 0 && smp.tiu_ms <= 0.0) {
            prev_was_prefill = false;
            prev_prefill_end_ms = -1.0;
            continue;
        }

        // Trailing single-token output-head launch(es) immediately following a Prefill pass
        // belong to the Prefill benchmark's wall time (supports both fused decode and multi-launch
        // C2C=0 TP where lm_head DDR exceeds the median per-layer DDR and follows a final AllReduce).
        const bool near_prev_pp = (prev_prefill_end_ms >= 0.0 && smp.start_ms <= prev_prefill_end_ms + 15.0);
        bool followed_by_boundary = false;
        if (smp.phase == SimPhaseKind::Decode && (prev_was_prefill || near_prev_pp)) {
            for (size_t j = idx + 1u; j < samples_.size() && j <= idx + 4u; ++j) {
                const auto& nxt = samples_[j];
                if (nxt.tiu_flops == 0 || nxt.phase == SimPhaseKind::Prefill) {
                    followed_by_boundary = true;
                    break;
                }
                if (has_span && nxt.start_ms > smp.end_ms + 2.0) break;
            }
        }
        const bool is_prefill_tail_head =
            (smp.phase == SimPhaseKind::Decode && (prev_was_prefill || near_prev_pp) &&
             ((max_dec_ddr > 0 && smp.ddr_bytes < (max_dec_ddr * 48ULL) / 100ULL) ||
              (followed_by_boundary && smp.max_mm2_m == 0u)));

        if (smp.phase == SimPhaseKind::Prefill || is_prefill_tail_head) {
            s.prefill_launches++;
            if (smp.phase == SimPhaseKind::Prefill) {
                s.prefill_tokens += smp.inferred_tokens;
                prefill_mm2_flops += smp.mm2_flops;
                prefill_max_tokens_per_launch =
                    std::max<uint64_t>(prefill_max_tokens_per_launch, smp.inferred_tokens);
                if (has_span) prev_prefill_end_ms = std::max(prev_prefill_end_ms, smp.end_ms);
                prev_was_prefill = true;
            } else {
                tail_head_mm2_flops += smp.mm2_flops;
                if (prev_was_prefill) tail_head_steps++;
                prev_was_prefill = false; // still keep prev_prefill_end_ms so sibling TP ranks match near_prev_pp
            }
            if (has_span) {
                pp_intervals.emplace_back(smp.start_ms, smp.end_ms);
            } else {
                s.prefill_total_ms += smp.total_ms;
            }
        } else {
            s.decode_launches++;
            all_decode_samples.push_back(&smp);
            if (smp.dev_id == 0) dev0_decode_samples.push_back(&smp);
            decode_mm2_flops += smp.mm2_flops;
            if (has_span) {
                tg_intervals.emplace_back(smp.start_ms, smp.end_ms);
            } else {
                s.decode_total_ms += smp.total_ms;
            }
            prev_was_prefill = false;
            prev_prefill_end_ms = -1.0;
        }
    }

    auto union_duration = [](std::vector<std::pair<double, double>>& ivs) -> double {
        if (ivs.empty()) return 0.0;
        std::sort(ivs.begin(), ivs.end());
        double total = 0.0;
        double cur_l = ivs[0].first;
        double cur_r = ivs[0].second;
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].first <= cur_r) {
                cur_r = std::max(cur_r, ivs[i].second);
            } else {
                total += (cur_r - cur_l);
                cur_l = ivs[i].first;
                cur_r = ivs[i].second;
            }
        }
        total += (cur_r - cur_l);
        return total;
    };

    // Include causal interconnect transfer intervals so non-overlapped PCIe AllReduce gaps
    // contribute their true wall-time latency while overlapped PP handoffs remain hidden.
    for (const auto& iv : pp_xfer_intervals_) {
        if (iv.second > iv.first) {
            pp_intervals.push_back(iv);
            all_intervals.push_back(iv);
        }
    }
    for (const auto& iv : tg_xfer_intervals_) {
        if (iv.second > iv.first) {
            tg_intervals.push_back(iv);
            all_intervals.push_back(iv);
        }
    }

    if (!pp_intervals.empty()) s.prefill_total_ms += union_duration(pp_intervals);
    if (!tg_intervals.empty()) s.decode_total_ms += union_duration(tg_intervals);
    s.total_ms = !all_intervals.empty()
                     ? union_duration(all_intervals)
                     : (s.prefill_total_ms + s.decode_total_ms);

    // Exact physical decode token count: match the repeating end-of-step launch signature on dev 0
    // (works identically for 1-launch fused decode, 2/4-stage PP, 40-launch MoE, and 65-launch C2C=0 TP).
    if (override_decode_tokens == 0 && s.decode_launches > 0) {
        const auto& seq = !dev0_decode_samples.empty() ? dev0_decode_samples : all_decode_samples;
        if (seq.size() <= 1u) {
            s.decode_tokens = seq.size();
        } else {
            const auto* last = seq.back();
            auto same_sig = [](const LaunchTimingSample* a, const LaunchTimingSample* b) -> bool {
                if (a->is_multi_chip != b->is_multi_chip) return false;
                auto close_u64 = [](uint64_t x, uint64_t y) -> bool {
                    const uint64_t mx = std::max(x, y);
                    if (mx == 0) return true;
                    const uint64_t diff = (x > y) ? (x - y) : (y - x);
                    return diff * 20ULL <= mx; // within 5%
                };
                return close_u64(a->ddr_bytes, b->ddr_bytes) && close_u64(a->tiu_flops, b->tiu_flops);
            };
            uint64_t matches = 0;
            for (const auto* item : seq) {
                if (same_sig(item, last)) matches++;
            }
            s.decode_tokens = std::max<uint64_t>(1ULL, matches);
        }
    }

    // Reconstruct physical prefill token count using MM2 FLOP conservation:
    // subtract trailing lm_head MM2 FLOPs from per-token decode MM2 FLOPs so body FLOPs match exactly.
    if (override_prefill_tokens == 0 && s.prefill_launches > 1u && prefill_max_tokens_per_launch > 0) {
        if (s.decode_tokens > 0 && decode_mm2_flops > 0 && prefill_mm2_flops > 0) {
            double dec_mm2_per_tok =
                static_cast<double>(decode_mm2_flops) / static_cast<double>(s.decode_tokens);
            if (tail_head_steps > 0 && tail_head_mm2_flops > 0) {
                const double head_per_step =
                    static_cast<double>(tail_head_mm2_flops) / static_cast<double>(tail_head_steps);
                if (head_per_step < 0.5 * dec_mm2_per_tok) {
                    dec_mm2_per_tok -= head_per_step;
                }
            }
            const double raw_toks = static_cast<double>(prefill_mm2_flops) / std::max(1.0, dec_mm2_per_tok);
            const double ubatch = static_cast<double>(prefill_max_tokens_per_launch);
            const uint64_t est_ubatches = std::max<uint64_t>(
                1ULL, static_cast<uint64_t>(std::llround(raw_toks / ubatch)));
            s.prefill_tokens = est_ubatches * prefill_max_tokens_per_launch;
        }
    }

    // Allow explicit environment overrides when caller knows exact benchmark token counts
    if (override_prefill_tokens == 0) {
        if (const char* ep = std::getenv("CV84X6_SIM_PREFILL_TOKENS"); ep && ep[0] != '\0') {
            const uint64_t v = std::strtoull(ep, nullptr, 10);
            if (v > 0) s.prefill_tokens = v;
        }
    }
    if (override_decode_tokens == 0) {
        if (const char* ed = std::getenv("CV84X6_SIM_DECODE_TOKENS"); ed && ed[0] != '\0') {
            const uint64_t v = std::strtoull(ed, nullptr, 10);
            if (v > 0) s.decode_tokens = v;
        }
    }

    // Apply per-decode-token ARM A55 fixed host graph+sampling overhead + BF16 logits readback/argmax ONCE per token
    // (only for real ISA-executed runs with decoded BDC/GDMA commands, not synthetic pre-populated samples).
    double per_tok_host_ms = 0.0;
    if (s.decode_tokens > 0 && (s.total_bdc_cmds > 0 || s.total_gdma_cmds > 0)) {
        const auto& host_l = profile_.hw.host_for_chip(static_cast<uint32_t>(std::clamp(observed_logits_dev_, 0, 3)));
        per_tok_host_ms = (profile_.host_dispatch_us + 220.0) * 1e-3;
        if (observed_logits_bytes_ > 0) {
            const double read_us = InterconnectProfile::interp_curve_us(
                host_l.supports_mmap ? host_l.mmap_d2s_us : host_l.dma_d2s_us,
                static_cast<size_t>(observed_logits_bytes_));
            // Logits tensor on CV84X6 is BF16 (2 bytes/elem), matching hw_profile host_logits_argmax_ns_per_elem
            const double vocab_elems = static_cast<double>(observed_logits_bytes_) / 2.0;
            const double argmax_us = vocab_elems * host_l.host_logits_argmax_ns_per_elem * 1e-3;
            per_tok_host_ms += (read_us + argmax_us) * 1e-3;
        }
    }
    const double total_dec_host_ms = per_tok_host_ms * static_cast<double>(s.decode_tokens);

    s.interconnect_ms += extra_interconnect_ms_;
    s.total_interconnect_bytes = extra_interconnect_bytes_;
    s.host_ms += total_dec_host_ms;
    s.decode_total_ms += total_dec_host_ms;
    s.total_ms = std::max(s.total_ms, s.prefill_total_ms + s.decode_total_ms);

    if (override_prefill_tokens > 0) s.prefill_tokens = override_prefill_tokens;
    if (override_decode_tokens > 0) s.decode_tokens = override_decode_tokens;

    if (s.prefill_total_ms > 0.0 && s.prefill_tokens > 0) {
        s.predicted_prefill_tps = static_cast<double>(s.prefill_tokens) / (s.prefill_total_ms * 1e-3);
    }
    if (s.decode_total_ms > 0.0 && s.decode_tokens > 0) {
        s.predicted_decode_tps = static_cast<double>(s.decode_tokens) / (s.decode_total_ms * 1e-3);
    }

    if (s.total_ms > 0.0) {
        const double n_dev_scale = static_cast<double>(std::max<size_t>(1u, topo_.num_devices()));
        const double avg_tiu_ms = s.tiu_ms / n_dev_scale;
        const double avg_gdma_ms = s.gdma_ms / n_dev_scale;
        const double busy_ms = std::min(s.total_ms, std::max(avg_tiu_ms, avg_gdma_ms));
        s.core_utilization_pct = std::min(100.0, (busy_ms / s.total_ms) * 100.0);
        s.bubble_pct = std::min(100.0, ((s.bubble_ms / n_dev_scale) / s.total_ms) * 100.0);
        const double achieved_gbps = (static_cast<double>(s.total_ddr_bytes) * 1e-9) / (s.total_ms * 1e-3);
        const double total_peak_gbps = profile_.ddr_peak_gbps * n_dev_scale;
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
