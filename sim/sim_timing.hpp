#pragma once

#include "sim_isa_decode.hpp"
#include "sim_profile.hpp"
#include "sim_topology.hpp"

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace cv84x6::sim {

enum class SimPhaseKind : uint8_t {
    Prefill = 0,
    Decode = 1,
};

struct LaunchTimingSample {
    int dev_id = 0;
    uint32_t num_cores = 4u;
    SimPhaseKind phase = SimPhaseKind::Decode;
    uint32_t inferred_tokens = 1u;

    double tiu_ms = 0.0;          // Active TIU compute time (core-averaged)
    double gdma_ms = 0.0;         // Active GDMA transfer time (core-averaged)
    double interconnect_ms = 0.0; // C2C / PCIe / Switch / Cascade transfer time
    double fw_ms = 0.0;           // Firmware launch/sync + MsgSync overhead
    double host_ms = 0.0;         // Non-overlapped ARM host scheduling overhead
    double total_ms = 0.0;        // End-to-end discrete-event wall time for this launch
    double bubble_ms = 0.0;       // Engine idle/stall bubble time inside launch

    uint64_t bdc_cmds = 0;
    uint64_t gdma_cmds = 0;
    uint64_t cdma_cmds = 0;
    uint64_t msg_sync_barriers = 0;
    uint64_t ddr_bytes = 0;
    uint64_t l2_bytes = 0;
    uint64_t tiu_flops = 0;
};

struct SimTimingSummary {
    SimTopoKind topo = SimTopoKind::SingleSoc;
    SimExecMode exec_mode = SimExecMode::FullCuda;
    bool cuda_active = false;
    std::string cuda_gpu_name;
    std::string cuda_mem_mode;

    uint64_t total_launches = 0;
    uint64_t prefill_launches = 0;
    uint64_t decode_launches = 0;
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 0;

    double prefill_total_ms = 0.0;
    double decode_total_ms = 0.0;
    double predicted_prefill_tps = 0.0;
    double predicted_decode_tps = 0.0;

    double tiu_ms = 0.0;
    double gdma_ms = 0.0;
    double interconnect_ms = 0.0;
    double fw_ms = 0.0;
    double host_ms = 0.0;
    double total_ms = 0.0;
    double bubble_ms = 0.0;

    double core_utilization_pct = 0.0;
    double ddr_bw_utilization_pct = 0.0;
    double bubble_pct = 0.0;

    uint64_t total_bdc_cmds = 0;
    uint64_t total_gdma_cmds = 0;
    uint64_t total_cdma_cmds = 0;
    uint64_t total_ddr_bytes = 0;
    uint64_t total_interconnect_bytes = 0;
    uint64_t total_tiu_flops = 0;
    uint64_t cuda_kernels_launched = 0;
    double cuda_kernel_ms = 0.0;
    uint64_t peak_ion_bytes = 0;
};

// 9-Engine (4x TIU + 4x GDMA + 1x CDMA) discrete-event microarchitecture timing engine
// with shared LPDDR5X contention, multi-chip C2C/PCIe/Switch/Cascade congestion modeling,
// and structured JSON / bilingual report generation.
class SimTimingEngine {
public:
    SimTimingEngine(const SimHwProfile& profile, const SimTopologyConfig& topo);

    // Evaluate a single-chip multi-core (1/2/4-core) launch using exact cmd_id_dep & MsgSync timelines.
    LaunchTimingSample simulate_single_chip_launch(
        int dev_id,
        uint32_t num_cores,
        const std::array<std::vector<SimDecodedBdc>, kCoreNum>& bdc_streams,
        const std::array<std::vector<SimDecodedGdma>, kCoreNum>& gdma_streams,
        uint32_t group_repeat = 1u);

    // Evaluate a synchronized multi-chip (2-chip C2C or 4-chip cascade/switch) launch
    // across N chips including 9-engine overlap and CDMA interconnect rendezvous.
    LaunchTimingSample simulate_multi_chip_launch(
        uint32_t chip_num,
        uint32_t num_cores,
        const std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>>& rank_bdc,
        const std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>>& rank_gdma,
        const std::vector<std::vector<SimDecodedCdma>>& rank_cdma);

    // Record an explicit cross-chip interconnect transfer (e.g. DeviceLink d2s/s2d or DirectMmapDma
    // or multi-chip Switch/Cascade point-to-point / AllReduce flow) onto the congestion timeline.
    double record_interconnect_transfer(int src_dev, int dst_dev, uint64_t bytes,
                                        bool is_direct_mmap, bool is_allreduce = false,
                                        uint32_t concurrent_flows = 1u);

    // Record a completed launch sample into the running report accumulator.
    void commit_sample(const LaunchTimingSample& sample);

    // Update runtime metadata (CUDA status, peak ION, exec mode) for the final report.
    void set_runtime_meta(SimExecMode exec_mode, bool cuda_active,
                          const std::string& gpu_name, const std::string& cuda_mem_mode,
                          uint64_t cuda_kernels, double cuda_kernel_ms,
                          uint64_t peak_ion_bytes);

    void reset();
    SimTimingSummary summarize(uint64_t override_prefill_tokens = 0,
                               uint64_t override_decode_tokens = 0) const;

    const SimHwProfile& profile() const noexcept { return profile_; }
    const SimTopologyConfig& topology() const noexcept { return topo_; }

    // Serialization and human-readable formatting helpers
    static std::string to_json(const SimTimingSummary& s);
    static bool from_json(const std::string& json_text, SimTimingSummary& out, std::string* err = nullptr);
    static std::string format_report(const SimTimingSummary& s, const std::string& lang = "zh");

private:
    double bdc_op_duration_ns(const SimDecodedBdc& cmd, uint64_t& out_flops) const noexcept;
    double gdma_op_duration_ns(const SimDecodedGdma& cmd, uint32_t concurrent_ddr_cores,
                               uint64_t& out_ddr_bytes, uint64_t& out_l2_bytes,
                               bool& out_uses_ddr) const noexcept;

    SimHwProfile profile_;
    SimTopologyConfig topo_;

    mutable std::mutex mu_;
    std::vector<LaunchTimingSample> samples_;
    double extra_interconnect_ms_ = 0.0;
    uint64_t extra_interconnect_bytes_ = 0;

    // Multi-chip link congestion clocks (in ns) for Switch fabric and Cascade links 0..2
    std::array<double, 4> ep_link_clock_ns_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 3> cascade_link_clock_ns_ = {0.0, 0.0, 0.0};
    double switch_fabric_clock_ns_ = 0.0;

    SimExecMode exec_mode_ = SimExecMode::FullCuda;
    bool cuda_active_ = false;
    std::string cuda_gpu_name_;
    std::string cuda_mem_mode_ = "cpu_fallback";
    uint64_t cuda_kernels_launched_ = 0;
    double cuda_kernel_ms_ = 0.0;
    uint64_t peak_ion_bytes_ = 0;
};

} // namespace cv84x6::sim
