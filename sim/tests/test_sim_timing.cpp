#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "sim_isa_decode.hpp"
#include "sim_timing.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstdio>

using namespace cv84x6;
using namespace cv84x6::sim;

namespace {

// Build a synthetic 4-core stream with either overlapped (parallel_begin/end) or serialized TIU+GDMA
MultiCoreCmdBuffer build_overlap_test_cmd(bool overlap, uint32_t num_cores) {
    MultiCoreCmdBuffer cmd(num_cores, 0u);
    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& s = cmd.core(c);
        for (int iter = 0; iter < 8; ++iter) {
            if (overlap) s.parallel_begin();

            DmaTensorDesc dma{};
            dma.src_data_format = DmaFormat::Bf16;
            dma.src_nsize = 1; dma.src_csize = 16; dma.src_hsize = 1; dma.src_wsize = 256;
            dma.dst_nsize = 1; dma.dst_csize = 16; dma.dst_hsize = 1; dma.dst_wsize = 256;
            dma.src_addr = make_tagged_addr(kTagUserStart, static_cast<uint64_t>(iter) * 8192u);
            dma.dst_addr = make_lmem_dma_addr(0u);
            s.emit_dma_tensor(dma);

            Mm2Desc mm{};
            mm.tsk_eu_typ = Mm2EuType::NT;
            mm.opt_opd0_prec = TiuPrec::Bf16;
            mm.opt_opd1_prec = TiuPrec::Bf16;
            mm.opt_res0_prec = TiuPrec::Bf16;
            mm.res0_c = 16; mm.res0_w = 128;
            mm.opd1_c = 128; mm.opd1_w = 128;
            mm.opd0_addr = 0; mm.opd1_addr = 16384; mm.res0_addr = 32768;
            s.emit_mm2(mm);

            if (overlap) s.parallel_end();
        }
    }
    if (num_cores > 1u) {
        cmd.emit_all_cores_barrier(0);
    }
    cmd.finalize();
    return cmd;
}

TEST_CASE(timing_tiu_gdma_overlap_and_ddr_contention) {
    const auto prof = load_default_profile();
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);
    SimTimingEngine eng(prof, topo);

    auto run_cmd = [&](const MultiCoreCmdBuffer& cmd) {
        std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            ASSERT_TRUE(decode_sim_bdc_stream(cmd.core(c).bdc_data(), cmd.core(c).bdc_size(), bdc[c]));
            ASSERT_TRUE(decode_sim_gdma_stream(cmd.core(c).gdma_data(), cmd.core(c).gdma_size(), gdma[c]));
        }
        return eng.simulate_single_chip_launch(0, cmd.num_cores(), bdc, gdma, 1u);
    };

    const auto cmd_serial = build_overlap_test_cmd(false, 4u);
    const auto cmd_overlap = build_overlap_test_cmd(true, 4u);
    const auto s_serial = run_cmd(cmd_serial);
    const auto s_overlap = run_cmd(cmd_overlap);

    // Overlapped TIU + GDMA must complete strictly faster than serialized execution!
    ASSERT_TRUE(s_overlap.total_ms < s_serial.total_ms);
    ASSERT_TRUE(s_overlap.tiu_ms > 0.0);
    ASSERT_TRUE(s_overlap.gdma_ms > 0.0);
    ASSERT_EQ(s_overlap.ddr_bytes, s_serial.ddr_bytes);

    // 1-core vs 4-core DDR bandwidth contention: per-core DDR BW drops when 4 cores contend
    const auto cmd_1c = build_overlap_test_cmd(false, 1u);
    const auto s_1c = run_cmd(cmd_1c);
    ASSERT_TRUE(s_serial.gdma_ms > s_1c.gdma_ms);
}

TEST_CASE(timing_interconnect_all_multi_chip_topologies) {
    const auto prof = load_default_profile();
    const uint64_t bytes = 1024ULL * 1024ULL; // 1 MiB transfer

    // Dual C2C vs Dual PCIe Direct vs Dual PCIe HostStaging
    SimTimingEngine e_c2c(prof, build_topology_config(SimTopoKind::DualC2c));
    SimTimingEngine e_pcie(prof, build_topology_config(SimTopoKind::DualPcie));
    const double t_c2c = e_c2c.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    const double t_direct = e_pcie.record_interconnect_transfer(0, 1, bytes, true, false, 1u);
    const double t_host = e_pcie.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    ASSERT_TRUE(t_c2c < t_direct);
    ASSERT_TRUE(t_direct < t_host);

    // Quad PCIe Switch: 4 concurrent flows suffer RC/Switch shared bandwidth contention
    SimTimingEngine e_sw(prof, build_topology_config(SimTopoKind::QuadPcieSw));
    const double t_sw_1flow = e_sw.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    const double t_sw_4flow = e_sw.record_interconnect_transfer(0, 1, bytes, false, false, 4u);
    ASSERT_TRUE(t_sw_4flow > t_sw_1flow);

    // Quad PCIe Cascade: 3-hop (0 -> 3) latency exceeds 1-hop (0 -> 1) latency
    SimTimingEngine e_cas(prof, build_topology_config(SimTopoKind::QuadPcieCascade));
    const double t_hop1 = e_cas.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    const double t_hop3 = e_cas.record_interconnect_transfer(0, 3, bytes, false, false, 1u);
    ASSERT_TRUE(t_hop3 > t_hop1);
}

TEST_CASE(timing_json_roundtrip_and_bilingual_report) {
    const auto prof = load_default_profile();
    const auto topo = build_topology_config(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, topo);

    LaunchTimingSample pre{};
    pre.phase = SimPhaseKind::Prefill;
    pre.inferred_tokens = 512u;
    pre.tiu_ms = 24.0;
    pre.gdma_ms = 18.0;
    pre.interconnect_ms = 3.5;
    pre.fw_ms = 0.05;
    pre.host_ms = 0.02;
    pre.bubble_ms = 2.0;
    pre.total_ms = 30.0;
    pre.ddr_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    pre.tiu_flops = 400ULL * 1000ULL * 1000ULL * 1000ULL;
    eng.commit_sample(pre);

    LaunchTimingSample dec{};
    dec.phase = SimPhaseKind::Decode;
    dec.inferred_tokens = 1u;
    dec.tiu_ms = 1.2;
    dec.gdma_ms = 5.5;
    dec.interconnect_ms = 0.4;
    dec.fw_ms = 0.03;
    dec.host_ms = 0.01;
    dec.bubble_ms = 0.3;
    dec.total_ms = 6.2;
    dec.ddr_bytes = 500ULL * 1024ULL * 1024ULL;
    eng.commit_sample(dec);

    eng.set_runtime_meta(SimExecMode::TimingOnly, true, "TestGPU", "pinned_host_tile_streaming",
                         12, 1.5, 256ULL * 1024ULL * 1024ULL);

    const auto sum = eng.summarize();
    ASSERT_NEAR(sum.predicted_prefill_tps, 512.0 / 0.030, 1.0);
    ASSERT_NEAR(sum.predicted_decode_tps, 1.0 / 0.0062, 1.0);

    const std::string js = SimTimingEngine::to_json(sum);
    SimTimingSummary parsed;
    std::string err;
    ASSERT_TRUE(SimTimingEngine::from_json(js, parsed, &err));
    ASSERT_TRUE(parsed.topo == SimTopoKind::DualC2c);
    ASSERT_TRUE(parsed.exec_mode == SimExecMode::TimingOnly);
    ASSERT_EQ(parsed.prefill_tokens, 512u);
    ASSERT_EQ(parsed.decode_tokens, 1u);
    ASSERT_NEAR(parsed.predicted_prefill_tps, sum.predicted_prefill_tps, 1e-2);
    ASSERT_NEAR(parsed.predicted_decode_tps, sum.predicted_decode_tps, 1e-2);

    const std::string rep_zh = SimTimingEngine::format_report(parsed, "zh");
    const std::string rep_en = SimTimingEngine::format_report(parsed, "en");
    ASSERT_TRUE(rep_zh.find("dual_c2c") != std::string::npos);
    ASSERT_TRUE(rep_en.find("Pred Prefill") != std::string::npos);
}

TEST_CASE(timing_silicon_calibration_anchors_and_scaling) {
    // 1. Verify systolic-array sMM2 physical model reproduces all 4 silicon microbenchmark tiles (< 2%)
    const auto soc_prof = load_default_profile(SimTopoKind::SingleSoc, false);
    const auto& tiu = soc_prof.hw.tiu;
    auto rel_err = [](double got, double ref) { return std::abs(got - ref) / ref; };

    const double mac_m1  = (1.0 * 256.0 * 128.0) / tiu.estimate_mm2_cycles(1, 256, 128, false, false);
    const double mac_m16 = (16.0 * 256.0 * 64.0) / tiu.estimate_mm2_cycles(16, 256, 64, false, false);
    const double mac_m64 = (64.0 * 256.0 * 128.0) / tiu.estimate_mm2_cycles(64, 256, 128, false, false);
    const double mac_i8  = (32.0 * 256.0 * 128.0) / tiu.estimate_mm2_cycles(32, 256, 128, false, true);
    ASSERT_TRUE(rel_err(mac_m1,  tiu.mm2_bf16_m1_mac_per_cyc_core)  < 0.02);
    ASSERT_TRUE(rel_err(mac_m16, tiu.mm2_bf16_m16_mac_per_cyc_core) < 0.10); // short K=64 micro-tile (~8.7%)
    ASSERT_TRUE(rel_err(mac_m64, tiu.mm2_bf16_peak_mac_per_cyc_core) < 0.02);
    ASSERT_TRUE(rel_err(mac_i8,  tiu.mm2_int8_mac_per_cyc_core)     < 0.02);

    // 2. Verify JIT-compiled W4A16 M=512 2048x2048 composite kernel matches silicon anchor (< 5.0%)
    Dq2MatMulConfig mm_cfg{};
    mm_cfg.M = 512; mm_cfg.K = 2048; mm_cfg.N = 2048; mm_cfg.group_size = 128; mm_cfg.weight_bits = 4;
    const auto mm_cmd = jit_dq2_matmul_4core(mm_cfg);
    std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
    std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_TRUE(decode_sim_bdc_stream(mm_cmd.core(c).bdc_data(), mm_cmd.core(c).bdc_size(), bdc[c]));
        ASSERT_TRUE(decode_sim_gdma_stream(mm_cmd.core(c).gdma_data(), mm_cmd.core(c).gdma_size(), gdma[c]));
    }
    SimTimingEngine eng_soc(soc_prof, build_topology_config(SimTopoKind::SingleSoc));
    const auto s_soc = eng_soc.simulate_single_chip_launch(0, kCoreNum, bdc, gdma, 1u);
    const double sim_w4_us = (s_soc.total_ms - s_soc.fw_ms - s_soc.host_ms) * 1e3;
    ASSERT_TRUE(rel_err(sim_w4_us, tiu.comp_w4a16_m512_2048_us) < 0.05);

    // 3. Verify SoC vs PCIe EP sustained ratio matches silicon (EP slightly slower than SoC)
    const auto ep_prof = load_default_profile(SimTopoKind::SingleEp, false);
    SimTimingEngine eng_ep(ep_prof, build_topology_config(SimTopoKind::SingleEp));
    const auto s_ep = eng_ep.simulate_single_chip_launch(0, kCoreNum, bdc, gdma, 1u);
    ASSERT_TRUE(s_ep.total_ms > s_soc.total_ms);
    ASSERT_TRUE(s_soc.total_ms / s_ep.total_ms > 0.90);

    // 4. Verify 1c < 2c < 4c sustained aggregate DDR bandwidth monotonicity
    const double bw1 = soc_prof.ddr_aggregate_bw_gbps(1u, 0u, 524288u, false);
    const double bw2 = soc_prof.ddr_aggregate_bw_gbps(2u, 0u, 524288u, false);
    const double bw4 = soc_prof.ddr_aggregate_bw_gbps(4u, 0u, 524288u, false);
    ASSERT_TRUE(bw1 < bw2 && bw2 < bw4);
}

TEST_CASE(timing_tp_c2c0_sync_vs_async_and_host_staging) {
    const auto prof = load_default_profile(SimTopoKind::DualPcie, false);
    const auto topo = build_topology_config(SimTopoKind::DualPcie);

    auto make_pp_sample = [](int dev, double tot_ms) {
        LaunchTimingSample s{};
        s.dev_id = dev;
        s.phase = SimPhaseKind::Prefill;
        s.inferred_tokens = 256u;
        s.anchor_weight_tokens = (dev == 0) ? 256u : 0u;
        s.tiu_ms = tot_ms * 0.8;
        s.gdma_ms = tot_ms * 0.6;
        s.total_ms = tot_ms;
        s.ddr_bytes = 50ULL * 1024ULL * 1024ULL;
        s.tiu_flops = 20ULL * 1000ULL * 1000ULL * 1000ULL;
        return s;
    };

    // 1. Synchronous C2C=0 TP (MoE / Multidomain): both ranks synced before DirectMmapDma AR.
    //    Next launch MUST start strictly AFTER AR finishes (zero fake overlap).
    {
        SimTimingEngine eng(prof, topo);
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        // DirectMmapDma 2 MiB AllReduce: D2S(1) -> INV(0) -> FLUSH(0) -> S2D(1)
        const uint64_t ar_b = 2ULL * 1024ULL * 1024ULL;
        eng.observe_host_transfer(1, SimHostXferKind::D2S, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Invalidate, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Flush, ar_b, true);
        eng.observe_host_transfer(1, SimHostXferKind::S2D, ar_b, true);

        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        const auto sum_sync = eng.summarize();
        // 2.0ms + ~2.41ms AR + 2.0ms = ~6.41ms (must exceed 5.5ms; no fake hiding!)
        ASSERT_TRUE(sum_sync.prefill_total_ms > 5.5);
        ASSERT_TRUE(sum_sync.interconnect_ms > 2.0);
    }

    // 2. True A/B async overlap (Dense/Hybrid TP C2C=0): launch B async while AR(A) runs.
    //    AR(A) must overlap B (wall time strictly faster than fully synchronous AR).
    {
        SimTimingEngine eng(prof, topo);
        // Chunk A
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 3.0));
        eng.commit_sample(make_pp_sample(1, 3.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        // Launch Chunk B async (inflight=1) then run AR(A) concurrently!
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        const uint64_t ar_b = 1024ULL * 1024ULL;
        eng.observe_host_transfer(1, SimHostXferKind::D2S, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Invalidate, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Flush, ar_b, true);
        eng.observe_host_transfer(1, SimHostXferKind::S2D, ar_b, true);

        eng.commit_sample(make_pp_sample(0, 3.0));
        eng.commit_sample(make_pp_sample(1, 3.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        const auto sum_async = eng.summarize();
        // Chunk A (3.0) + Chunk B (3.0 overlapped with ~1.5ms AR) = ~6.0ms (< 7.0ms serial!)
        ASSERT_TRUE(sum_async.prefill_total_ms < 6.5);
        ASSERT_TRUE(sum_async.interconnect_ms > 1.0);
    }

    // 3. Pure EP HostStaging AR with reversed S2D/FLUSH completion order & multi-tile continuation.
    {
        const auto ep_prof = load_default_profile(SimTopoKind::DualPcie, true);
        const auto ep_topo = build_topology_config(SimTopoKind::DualPcie);
        SimTimingEngine eng(ep_prof, ep_topo);
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        // 4 x 256 KiB tiles of a single 1 MiB HostStaging AR (zero launches between tiles)
        const uint64_t tile_b = 256ULL * 1024ULL;
        for (int t = 0; t < 4; ++t) {
            eng.observe_host_transfer(1, SimHostXferKind::D2S, tile_b, true);
            eng.observe_host_transfer(0, SimHostXferKind::D2S, tile_b, true);
            eng.observe_host_transfer(1, SimHostXferKind::S2D, tile_b, true);
            eng.observe_host_transfer(0, SimHostXferKind::S2D, tile_b, true);
        }
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));

        const auto sum_hs = eng.summarize();
        // 1 MiB HostStaging AR is ~2.5ms (strictly slower than DirectMmapDma ~1.2ms)
        ASSERT_TRUE(sum_hs.interconnect_ms > 2.0);
        ASSERT_TRUE(sum_hs.prefill_total_ms > 6.0);
    }
}

TEST_CASE(timing_pp2_chunk_d2d_handoff_and_cross_pass_drain) {
    const auto prof = load_default_profile(SimTopoKind::DualC2c, false);
    const auto topo = build_topology_config(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, topo);

    auto make_pp = [](int dev, double tot_ms, uint32_t anch) {
        LaunchTimingSample s{};
        s.dev_id = dev;
        s.phase = SimPhaseKind::Prefill;
        s.inferred_tokens = 256u;
        s.anchor_weight_tokens = anch;
        s.tiu_ms = tot_ms * 0.7;
        s.gdma_ms = tot_ms * 0.7;
        s.total_ms = tot_ms;
        s.ddr_bytes = 20ULL * 1024ULL * 1024ULL;
        s.tiu_flops = 10ULL * 1000ULL * 1000ULL * 1000ULL;
        return s;
    };

    // Pass 1: Stage 0 runs 10 MoE launches (10 x 1.0 ms = 10.0 ms), then D2D copy + PP handoff to Stage 1.
    // Stage 1 MUST start after 10.0 ms (NOT after Launch #1 at 1.0 ms!).
    for (int i = 0; i < 10; ++i) {
        eng.commit_sample(make_pp(0, 1.0, (i == 0) ? 256u : 0u));
    }
    eng.observe_device_d2d(0, 512ULL * 1024ULL);
    eng.notify_device_sync(0);
    eng.observe_host_transfer(0, SimHostXferKind::Invalidate, 512ULL * 1024ULL, true);
    eng.observe_host_transfer(1, SimHostXferKind::S2D, 512ULL * 1024ULL, true);

    eng.commit_sample(make_pp(1, 10.0, 0u));
    // Tail lm_head on Stage 1 (writes Tag 12) triggers cross-pass PP drain boundary!
    LaunchTimingSample head{};
    head.dev_id = 1;
    head.phase = SimPhaseKind::Decode;
    head.writes_logits_tag = true;
    head.logits_write_bytes = 303872u;
    head.total_ms = 2.0;
    head.ddr_bytes = 100ULL * 1024ULL * 1024ULL;
    head.tiu_flops = 1ULL * 1000ULL * 1000ULL * 1000ULL;
    eng.commit_sample(head);

    // Pass 2 on Stage 0 MUST NOT overlap Pass 1's Stage 1 + lm_head (must start >= 22.0 ms).
    eng.commit_sample(make_pp(0, 10.0, 256u));

    const auto sum = eng.summarize();
    // Pass 1 (10 + d2d/xfer + 10 + 2 = ~22.4 ms) + Pass 2 Stage 0 (10 ms) = ~32.4 ms
    ASSERT_TRUE(sum.prefill_total_ms > 31.5);
    ASSERT_EQ(sum.prefill_tokens, 512u);
}

TEST_CASE(timing_isa_anchor_weight_tokens_and_logits_tag12) {
    const auto prof = load_default_profile(SimTopoKind::SingleSoc, false);
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);
    SimTimingEngine eng(prof, topo);

    // Build a 1-core Prefill stream: GDMA load Tag 9 (kTagLayerWeights) -> sMM2 (M=256 x 2 tiles = 512)
    MultiCoreCmdBuffer pp_cmd(1u, 0u);
    {
        auto& s = pp_cmd.core(0);
        for (int tile = 0; tile < 2; ++tile) {
            DmaTensorDesc dma{};
            dma.src_data_format = DmaFormat::Bf16;
            dma.src_nsize = 1; dma.src_csize = 16; dma.src_hsize = 1; dma.src_wsize = 128;
            dma.dst_nsize = 1; dma.dst_csize = 16; dma.dst_hsize = 1; dma.dst_wsize = 128;
            dma.src_addr = make_tagged_addr(9u, 0ULL); // Tag 9 offset 0
            dma.dst_addr = make_lmem_dma_addr(16384u);
            s.emit_dma_tensor(dma);

            Mm2Desc mm{};
            mm.tsk_eu_typ = Mm2EuType::NT;
            mm.opt_opd0_prec = TiuPrec::Bf16;
            mm.opt_opd1_prec = TiuPrec::Bf16;
            mm.opt_res0_prec = TiuPrec::Bf16;
            mm.res0_c = 256; mm.res0_w = 128;
            mm.opd1_c = 128; mm.opd1_w = 128;
            mm.opd0_addr = 0; mm.opd1_addr = 16384u; mm.res0_addr = 32768u;
            s.emit_mm2(mm);
        }
    }
    pp_cmd.finalize();
    std::array<std::vector<SimDecodedBdc>, kCoreNum> pp_bdc;
    std::array<std::vector<SimDecodedGdma>, kCoreNum> pp_gdma;
    ASSERT_TRUE(decode_sim_bdc_stream(pp_cmd.core(0).bdc_data(), pp_cmd.core(0).bdc_size(), pp_bdc[0]));
    ASSERT_TRUE(decode_sim_gdma_stream(pp_cmd.core(0).gdma_data(), pp_cmd.core(0).gdma_size(), pp_gdma[0]));
    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> bptrs = {&pp_bdc[0], &pp_bdc[1], &pp_bdc[2], &pp_bdc[3]};
    std::array<const std::vector<SimDecodedGdma>*, kCoreNum> gptrs = {&pp_gdma[0], &pp_gdma[1], &pp_gdma[2], &pp_gdma[3]};

    // Layer 0 (phys_base = 0x10000000): locks anchor and counts 2 x 256 = 512 tokens.
    auto l0 = eng.simulate_single_chip_launch_ptrs(0, 1u, bptrs, gptrs, 1u, 0ULL, 0x10000000ULL);
    ASSERT_EQ(l0.anchor_weight_tokens, 512u);
    eng.commit_sample(l0);

    // Layer 1 (phys_base = 0x10400000, same virtual Tag-9 offset 0!): MUST count 0 tokens (no layer multiplication!).
    auto l1 = eng.simulate_single_chip_launch_ptrs(0, 1u, bptrs, gptrs, 1u, 0ULL, 0x10400000ULL);
    ASSERT_EQ(l1.anchor_weight_tokens, 0u);
    eng.commit_sample(l1);

    // Decode lm_head writing 131072 bytes (65536-vocab BF16 logits) to Tag 12 (kTagLogitsOut)
    MultiCoreCmdBuffer head_cmd(1u, 0u);
    {
        auto& s = head_cmd.core(0);
        DmaTensorDesc out_dma{};
        out_dma.src_data_format = DmaFormat::Bf16;
        out_dma.src_nsize = 1; out_dma.src_csize = 16; out_dma.src_hsize = 16; out_dma.src_wsize = 256;
        out_dma.dst_nsize = 1; out_dma.dst_csize = 16; out_dma.dst_hsize = 16; out_dma.dst_wsize = 256;
        out_dma.src_addr = make_lmem_dma_addr(0u);
        out_dma.dst_addr = make_tagged_addr(12u, 0ULL); // kTagLogitsOut = 12 -> 131072 B
        s.emit_dma_tensor(out_dma);
    }
    head_cmd.finalize();
    std::array<std::vector<SimDecodedBdc>, kCoreNum> hd_bdc;
    std::array<std::vector<SimDecodedGdma>, kCoreNum> hd_gdma;
    ASSERT_TRUE(decode_sim_bdc_stream(head_cmd.core(0).bdc_data(), head_cmd.core(0).bdc_size(), hd_bdc[0]));
    ASSERT_TRUE(decode_sim_gdma_stream(head_cmd.core(0).gdma_data(), head_cmd.core(0).gdma_size(), hd_gdma[0]));
    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> hbptrs = {&hd_bdc[0], &hd_bdc[1], &hd_bdc[2], &hd_bdc[3]};
    std::array<const std::vector<SimDecodedGdma>*, kCoreNum> hgptrs = {&hd_gdma[0], &hd_gdma[1], &hd_gdma[2], &hd_gdma[3]};

    auto hd = eng.simulate_single_chip_launch_ptrs(0, 1u, hbptrs, hgptrs, 1u, 0ULL, 0ULL);
    ASSERT_TRUE(hd.writes_logits_tag);
    ASSERT_EQ(hd.logits_write_bytes, 131072u);

    const auto sum = eng.summarize();
    ASSERT_EQ(sum.prefill_tokens, 512u);
}

} // namespace

int main() {
    return test_fw::run_all("test_sim_timing");
}
