#pragma once

#include "sim_profile.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace cv84x6::sim {

// Exact 24-byte ABI matching libsophon c2c_port_info_v2 (verified by static_assert in src/runtime.cpp).
struct SimC2cPortInfoV2Abi {
    uint32_t chip_num = 0;
    uint32_t pcie_link_num = 0;
    uint16_t src_device_id[2] = {0, 0};
    uint16_t dst_device_id[2] = {0, 0};
    uint8_t src_pcie_id[2] = {0, 0};
    uint8_t dst_pcie_id[2] = {0, 0};
    int8_t send_port[2] = {-1, -1};
    int8_t recv_port[2] = {-1, -1};
};
static_assert(sizeof(SimC2cPortInfoV2Abi) == 24, "SimC2cPortInfoV2Abi must be 24 bytes");

struct VirtualHeapSpec {
    uint32_t heap_id = 0;
    uint64_t base_phys_addr = 0;
    uint64_t total_bytes = 0;
};

struct VirtualDeviceSpec {
    int dev_id = 0;
    bool is_soc = true; // true -> pcie_soc_mode=1 (mmap supported), false -> PCIe EP
    uint32_t chip_id = 0x1688u;
    uint32_t core_count = 4u;
    int domain_bdf = 0;
    std::vector<VirtualHeapSpec> heaps;
};

struct VirtualLinkRoute {
    int src_dev = 0;
    int dst_dev = 0;
    bool has_c2c = false;
    uint32_t hop_count = 0;       // 0 = same chip, 1 = direct/switch, |i-j| = cascade
    int8_t send_port = -1;
    int8_t recv_port = -1;
    std::vector<int> path_hops;   // Ordered list of intermediate link indices traversed
};

struct SimTopologyConfig {
    SimTopoKind kind = SimTopoKind::SingleSoc;
    SimMemTier mem_tier = SimMemTier::Mem32G;
    bool dual_all_ep = false; // If true, dual_c2c/dual_pcie makes both devices PCIe EP
    std::vector<VirtualDeviceSpec> devices;
    // Flat N x N matrix matching tpuRtGetTopologyV2 layout.
    std::vector<SimC2cPortInfoV2Abi> c2c_matrix;
    // Flat N x N routing table for interconnect simulation & congestion modeling.
    std::vector<VirtualLinkRoute> routes;

    size_t num_devices() const noexcept { return devices.size(); }
    const SimC2cPortInfoV2Abi& c2c_entry(size_t src, size_t dst) const {
        if (src >= devices.size() || dst >= devices.size()) throw std::out_of_range("Invalid topology rank");
        return c2c_matrix.at(src * devices.size() + dst);
    }
    const VirtualLinkRoute& route(size_t src, size_t dst) const {
        if (src >= devices.size() || dst >= devices.size()) throw std::out_of_range("Invalid topology rank");
        return routes.at(src * devices.size() + dst);
    }
    bool any_c2c_enabled() const noexcept;
};

// Build complete virtual topology configuration (devices, ION heaps, NxN C2C matrix, multi-hop routes).
SimTopologyConfig build_topology_config(SimTopoKind kind,
                                        SimMemTier tier = SimMemTier::Mem32G,
                                        bool dual_all_ep = false);

// Read topology configuration from environment variables:
//   CV84X6_SIM_TOPO       (default: single_soc)
//   CV84X6_SIM_MEM_TIER   (default: 32g)
//   CV84X6_SIM_DUAL_EP    (default: 0 -> SoC+EP for dual topologies; 1 -> 2x EP)
SimTopologyConfig build_topology_from_env();

// RAII virtual C2C INI directory manager (auto-creates chip0.ini..chipN.ini for probe_c2c_topology).
class VirtualC2cIniDir {
public:
    VirtualC2cIniDir() = default;
    ~VirtualC2cIniDir();

    VirtualC2cIniDir(const VirtualC2cIniDir&) = delete;
    VirtualC2cIniDir& operator=(const VirtualC2cIniDir&) = delete;

    // Create temporary directory with chip*.ini files if topo has C2C links and
    // export TPU_C2C_INI_DIR if not already set (or if force_override == true).
    bool setup(const SimTopologyConfig& topo, bool force_override = false);
    void cleanup() noexcept;

    const std::string& dir_path() const noexcept { return dir_path_; }
    bool active() const noexcept { return !dir_path_.empty(); }

private:
    std::string dir_path_;
    int owner_pid_ = 0;
    bool set_env_ = false;
    bool had_prev_env_ = false;
    std::string prev_env_;
};

} // namespace cv84x6::sim
