#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace cv84x6::sim {

enum class SimTopoKind : uint8_t {
    SingleSoc = 0,       // 1x SoC (TPU + VPP dual ION heaps, mmap enabled)
    SingleEp = 1,        // 1x PCIe EP (mmap disabled, Host<->EP DMA)
    DualC2c = 2,         // 2x chips with bidirectional hardware C2C CDMA link
    DualPcie = 3,        // 2x chips without C2C (PCIe HostStaging / DirectMmapDma)
    QuadPcieSw = 4,      // 4x PCIe Gen4 EP behind 1-hop star PCIe Switch
    QuadPcieCascade = 5, // 4x PCIe EP daisy-chain cascade (0 <-> 1 <-> 2 <-> 3)
};

enum class SimExecMode : uint8_t {
    FullCuda = 0,   // Full functional ISA execution with CUDA acceleration + timing
    FullCpu = 1,    // Full functional ISA execution on multi-threaded CPU + timing
    TimingOnly = 2, // Decode + 9-engine discrete-event timing only (skip arithmetic values)
};

enum class SimCudaMode : uint8_t {
    Auto = 0,     // Use CUDA if driver + GPU available, else seamlessly fall back to CPU
    ForceOn = 1,  // Require CUDA; fail explicitly if unavailable (never silently degrade)
    ForceOff = 2, // Disable CUDA completely; run multi-threaded CPU path
};

enum class SimCudaMemMode : uint8_t {
    Auto = 0,      // VRAM resident when GPU free VRAM fits virtual ION, else Pinned Host + Tile streaming
    Resident = 1,  // Force VRAM resident mode
    Streaming = 2, // Force Pinned Host + Tile streaming mode
};

enum class SimMemTier : uint8_t {
    Mem16G = 0,
    Mem32G = 1,
    Mem64G = 2,
};

inline const char* topo_name(SimTopoKind k) noexcept {
    switch (k) {
        case SimTopoKind::SingleSoc:       return "single_soc";
        case SimTopoKind::SingleEp:        return "single_ep";
        case SimTopoKind::DualC2c:         return "dual_c2c";
        case SimTopoKind::DualPcie:        return "dual_pcie";
        case SimTopoKind::QuadPcieSw:      return "quad_pcie_sw";
        case SimTopoKind::QuadPcieCascade: return "quad_pcie_cascade";
    }
    return "single_soc";
}

inline const char* exec_mode_name(SimExecMode m) noexcept {
    switch (m) {
        case SimExecMode::FullCuda:   return "full_cuda";
        case SimExecMode::FullCpu:    return "full_cpu";
        case SimExecMode::TimingOnly: return "timing_only";
    }
    return "full_cuda";
}

inline const char* cuda_mode_name(SimCudaMode m) noexcept {
    switch (m) {
        case SimCudaMode::Auto:     return "auto";
        case SimCudaMode::ForceOn:  return "1";
        case SimCudaMode::ForceOff: return "0";
    }
    return "auto";
}

inline SimTopoKind parse_topo_kind(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else if (ch == '-') s.push_back('_');
        else s.push_back(ch);
    }
    if (s.empty() || s == "single_soc" || s == "soc" || s == "1c_soc") return SimTopoKind::SingleSoc;
    if (s == "single_ep" || s == "ep" || s == "1c_ep") return SimTopoKind::SingleEp;
    if (s == "dual_c2c" || s == "2c_c2c" || s == "c2c") return SimTopoKind::DualC2c;
    if (s == "dual_pcie" || s == "2c_pcie") return SimTopoKind::DualPcie;
    if (s == "quad_pcie_sw" || s == "4c_pcie_sw" || s == "quad_sw") return SimTopoKind::QuadPcieSw;
    if (s == "quad_pcie_cascade" || s == "4c_pcie_cascade" || s == "quad_cascade") {
        return SimTopoKind::QuadPcieCascade;
    }
    throw std::invalid_argument("Invalid CV84X6_SIM_TOPO: '" + raw + "'");
}

inline SimExecMode parse_exec_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else if (ch == '-') s.push_back('_');
        else s.push_back(ch);
    }
    if (s.empty() || s == "full_cuda" || s == "cuda") return SimExecMode::FullCuda;
    if (s == "full_cpu" || s == "cpu") return SimExecMode::FullCpu;
    if (s == "timing_only" || s == "timing") return SimExecMode::TimingOnly;
    throw std::invalid_argument("Invalid CV84X6_SIM_EXEC_MODE: '" + raw + "'");
}

inline SimCudaMode parse_cuda_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s.empty() || s == "auto") return SimCudaMode::Auto;
    if (s == "1" || s == "on" || s == "true") return SimCudaMode::ForceOn;
    if (s == "0" || s == "off" || s == "false") return SimCudaMode::ForceOff;
    throw std::invalid_argument("Invalid CV84X6_SIM_CUDA: '" + raw + "' (expected auto|1|0)");
}

inline SimCudaMemMode parse_cuda_mem_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s.empty() || s == "auto") return SimCudaMemMode::Auto;
    if (s == "resident" || s == "vram") return SimCudaMemMode::Resident;
    if (s == "streaming" || s == "pinned" || s == "tile") return SimCudaMemMode::Streaming;
    throw std::invalid_argument("Invalid CV84X6_SIM_CUDA_MEM_MODE: '" + raw + "'");
}

inline SimMemTier parse_mem_tier(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s == "16g" || s == "16gb" || s == "16") return SimMemTier::Mem16G;
    if (s.empty() || s == "32g" || s == "32gb" || s == "32") return SimMemTier::Mem32G;
    if (s == "64g" || s == "64gb" || s == "64") return SimMemTier::Mem64G;
    throw std::invalid_argument("Invalid CV84X6_SIM_MEM_TIER: '" + raw + "' (expected 16g|32g|64g)");
}

// Microarchitecture physical hardware timing profile for CV84X6.
// Defaults reflect physical CV84X6 architecture specifications and can be overridden
// via Stage 1A calibrated hw_profile integration or JSON/environment overrides.
struct SimHwProfile {
    // --- Compute (TIU / BDC) ---
    double tiu_freq_ghz = 1.0;            // Core clock frequency (GHz)
    double bf16_macs_per_cycle = 2048.0;  // Per-core BF16 MACs/cycle (4 cores @ 1 GHz = 16.38 TFLOPS)
    double fp32_macs_per_cycle = 512.0;   // Per-core FP32 MACs/cycle
    double int8_macs_per_cycle = 4096.0;  // Per-core INT8 MACs/cycle
    double dq2_elems_per_cycle = 512.0;   // Per-core DQ2 dequant throughput (elems/cycle)
    double ar_elems_per_cycle = 256.0;    // Per-core vector AR throughput (16 lanes x 16 EU)
    double sfu_elems_per_cycle = 64.0;    // Per-core SFU (RSQRT/Taylor) throughput
    double reduce_elems_per_cycle = 256.0;// Per-core REDUCE throughput
    double cwbc_elems_per_cycle = 256.0;  // Per-core CW/BC transpose/broadcast throughput
    double tiu_cmd_startup_ns = 28.0;     // Per-descriptor TIU pipeline startup latency (ns)

    // --- On-Chip & LPDDR5X Memory Hierarchy ---
    double ddr_peak_gbps = 136.53;        // Theoretical 128-bit @ 8533 MT/s peak (GB/s)
    double ddr_eff_1c = 0.56;             // Effective sustained ratio with 1 active GDMA core
    double ddr_eff_2c = 0.72;             // Effective sustained aggregate ratio with 2 active cores
    double ddr_eff_4c = 0.80;             // Effective sustained aggregate ratio with 4 active cores
    double gdma_setup_ns = 45.0;          // Fixed GDMA descriptor issue/handshake latency (ns)
    double gdma_burst_half_bytes = 256.0; // Half-efficiency burst length for short transfers (B)
    double gdma_strided_eff = 0.55;       // Efficiency multiplier for non-unit inner stride
    double gdma_gather_eff = 0.42;        // Efficiency multiplier for indirect GDMA_gather
    double l2_sram_bw_gbps = 256.0;       // On-chip 1 MiB L2 SRAM effective bandwidth (GB/s)
    double l2_sram_lat_ns = 30.0;         // L2 SRAM access latency (ns)
    double lmem_bw_gbps = 512.0;          // Per-core LMEM internal copy bandwidth (GB/s)

    // --- Firmware, Synchronization & Host ---
    double msg_sync_ns = 65.0;            // Cross-core hardware MsgSync barrier latency (ns)
    double fw_launch_us_1c = 18.0;        // sg_api_multi_fullnet + sync round-trip (1 core, us)
    double fw_launch_us_2c = 22.0;        // sg_api_multi_fullnet + sync round-trip (2 cores, us)
    double fw_launch_us_4c = 26.0;        // sg_api_multi_fullnet + sync round-trip (4 cores, us)
    double host_dispatch_us = 12.0;       // Non-overlapped ARM host graph scheduling overhead (us)
    double host_logits_readback_us = 18.0;// Logits readback & sampling overhead per decode step (us)

    // --- Multi-Chip Interconnects ---
    // 1. Dual C2C CDMA hardware link
    double c2c_bw_gbps = 22.0;            // Bidirectional hardware C2C CDMA effective BW (GB/s/dir)
    double c2c_lat_us = 2.8;              // Per-CDMA transfer fixed latency (us)
    double c2c_pingpong_us = 1.2;         // L2 SRAM 512 KiB ping-pong synchronization overhead (us)

    // 2. Dual PCIe (DirectMmapDma vs HostStaging)
    double pcie_direct_bw_gbps = 10.5;    // DirectMmapDma effective bandwidth (GB/s)
    double pcie_direct_lat_us = 14.0;     // DirectMmapDma per-transfer latency (us)
    double pcie_host_bw_gbps = 8.5;       // HostStaging effective one-way PCIe DMA bandwidth (GB/s)
    double pcie_host_lat_us = 22.0;       // HostStaging per-call latency (us)
    double host_bf16_reduce_gbps = 24.0;  // ARM host NEON BF16 reduction throughput (GB/s)

    // 3. Quad PCIe Gen4 Switch (1-hop star topology + shared RC/Switch uplink contention)
    double pcie_sw_ep_bw_gbps = 11.5;     // Per-EP PCIe Gen4 x4/x8 link effective BW (GB/s)
    double pcie_sw_fabric_bw_gbps = 24.0; // Shared Switch/RC aggregate cross-section BW (GB/s)
    double pcie_sw_hop_lat_us = 1.8;      // 1-hop PCIe Switch forwarding latency (us)

    // 4. Quad PCIe Cascade / Daisy-Chain (0 <-> 1 <-> 2 <-> 3, multi-hop |i-j|)
    double pcie_cascade_link_bw_gbps = 10.0; // Per adjacent hop link effective BW (GB/s)
    double pcie_cascade_hop_lat_us = 3.2;    // Forwarding latency per hop |i - j| (us)

    double ddr_aggregate_bw_gbps(uint32_t active_cores) const noexcept {
        if (active_cores <= 1u) return ddr_peak_gbps * ddr_eff_1c;
        if (active_cores == 2u) return ddr_peak_gbps * ddr_eff_2c;
        if (active_cores == 3u) return ddr_peak_gbps * (0.5 * (ddr_eff_2c + ddr_eff_4c));
        return ddr_peak_gbps * ddr_eff_4c;
    }

    double fw_launch_us(uint32_t num_cores) const noexcept {
        if (num_cores <= 1u) return fw_launch_us_1c;
        if (num_cores == 2u) return fw_launch_us_2c;
        return fw_launch_us_4c;
    }
};

// Lightweight flat JSON key-value override loader (e.g. {"ddr_peak_gbps": 136.53, ...}).
inline bool apply_profile_json_overrides(const std::string& path, SimHwProfile& prof, std::string* err = nullptr) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (err) *err = "Cannot open profile JSON: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();

    auto parse_key = [&](const char* key, double& target) {
        const std::string needle = std::string("\"") + key + "\"";
        size_t pos = text.find(needle);
        if (pos == std::string::npos) return;
        pos = text.find(':', pos + needle.size());
        if (pos == std::string::npos) return;
        ++pos;
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
            ++pos;
        }
        char* endp = nullptr;
        const double val = std::strtod(text.c_str() + pos, &endp);
        if (endp != text.c_str() + pos) {
            target = val;
        }
    };

    parse_key("tiu_freq_ghz", prof.tiu_freq_ghz);
    parse_key("bf16_macs_per_cycle", prof.bf16_macs_per_cycle);
    parse_key("fp32_macs_per_cycle", prof.fp32_macs_per_cycle);
    parse_key("int8_macs_per_cycle", prof.int8_macs_per_cycle);
    parse_key("dq2_elems_per_cycle", prof.dq2_elems_per_cycle);
    parse_key("ar_elems_per_cycle", prof.ar_elems_per_cycle);
    parse_key("sfu_elems_per_cycle", prof.sfu_elems_per_cycle);
    parse_key("reduce_elems_per_cycle", prof.reduce_elems_per_cycle);
    parse_key("cwbc_elems_per_cycle", prof.cwbc_elems_per_cycle);
    parse_key("tiu_cmd_startup_ns", prof.tiu_cmd_startup_ns);
    parse_key("ddr_peak_gbps", prof.ddr_peak_gbps);
    parse_key("ddr_eff_1c", prof.ddr_eff_1c);
    parse_key("ddr_eff_2c", prof.ddr_eff_2c);
    parse_key("ddr_eff_4c", prof.ddr_eff_4c);
    parse_key("gdma_setup_ns", prof.gdma_setup_ns);
    parse_key("gdma_burst_half_bytes", prof.gdma_burst_half_bytes);
    parse_key("gdma_strided_eff", prof.gdma_strided_eff);
    parse_key("gdma_gather_eff", prof.gdma_gather_eff);
    parse_key("l2_sram_bw_gbps", prof.l2_sram_bw_gbps);
    parse_key("l2_sram_lat_ns", prof.l2_sram_lat_ns);
    parse_key("lmem_bw_gbps", prof.lmem_bw_gbps);
    parse_key("msg_sync_ns", prof.msg_sync_ns);
    parse_key("fw_launch_us_1c", prof.fw_launch_us_1c);
    parse_key("fw_launch_us_2c", prof.fw_launch_us_2c);
    parse_key("fw_launch_us_4c", prof.fw_launch_us_4c);
    parse_key("host_dispatch_us", prof.host_dispatch_us);
    parse_key("host_logits_readback_us", prof.host_logits_readback_us);
    parse_key("c2c_bw_gbps", prof.c2c_bw_gbps);
    parse_key("c2c_lat_us", prof.c2c_lat_us);
    parse_key("c2c_pingpong_us", prof.c2c_pingpong_us);
    parse_key("pcie_direct_bw_gbps", prof.pcie_direct_bw_gbps);
    parse_key("pcie_direct_lat_us", prof.pcie_direct_lat_us);
    parse_key("pcie_host_bw_gbps", prof.pcie_host_bw_gbps);
    parse_key("pcie_host_lat_us", prof.pcie_host_lat_us);
    parse_key("host_bf16_reduce_gbps", prof.host_bf16_reduce_gbps);
    parse_key("pcie_sw_ep_bw_gbps", prof.pcie_sw_ep_bw_gbps);
    parse_key("pcie_sw_fabric_bw_gbps", prof.pcie_sw_fabric_bw_gbps);
    parse_key("pcie_sw_hop_lat_us", prof.pcie_sw_hop_lat_us);
    parse_key("pcie_cascade_link_bw_gbps", prof.pcie_cascade_link_bw_gbps);
    parse_key("pcie_cascade_hop_lat_us", prof.pcie_cascade_hop_lat_us);
    return true;
}

inline SimHwProfile load_default_profile() {
    SimHwProfile prof;
    const char* p = std::getenv("CV84X6_SIM_PROFILE_JSON");
    if (p && p[0] != '\0') {
        apply_profile_json_overrides(p, prof, nullptr);
    }
    return prof;
}

} // namespace cv84x6::sim
