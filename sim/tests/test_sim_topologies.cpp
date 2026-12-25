#include "bmlib_runtime.h"
#include "sim_memory.hpp"
#include "sim_topology.hpp"
#include "test_framework.hpp"

#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int tpuRtSetupTopology();
int tpuRtGetTopologyV2(cv84x6::sim::SimC2cPortInfoV2Abi** matrix_buf);
int cv84x6_sim_reset_from_env();
}

using namespace cv84x6::sim;

namespace {

void configure_topo_env(const char* topo, const char* tier = "32g", const char* poison = "0") {
    ::setenv("CV84X6_SIM_TOPO", topo, 1);
    ::setenv("CV84X6_SIM_MEM_TIER", tier, 1);
    ::setenv("CV84X6_SIM_POISON", poison, 1);
    ::setenv("CV84X6_SIM_CUDA", "0", 1);
    ::unsetenv("TPU_C2C_INI_DIR");
    ASSERT_EQ(cv84x6_sim_reset_from_env(), 0);
}

TEST_CASE(topo_single_soc_tiers_and_heaps) {
    for (const char* tier : {"16g", "32g", "64g"}) {
        configure_topo_env("single_soc", tier, "1");
        int count = 0;
        ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
        ASSERT_EQ(count, 1);

        bm_handle_t h = nullptr;
        ASSERT_EQ(bm_dev_request(&h, 0), BM_SUCCESS);
        ASSERT_TRUE(h != nullptr);

        struct bm_misc_info misc{};
        ASSERT_EQ(bm_get_misc_info(h, &misc), BM_SUCCESS);
        ASSERT_EQ(misc.pcie_soc_mode, 1);
        ASSERT_EQ(misc.tpu_core_num, 4);

        unsigned int n_heaps = 0;
        ASSERT_EQ(bm_get_gmem_total_heap_num(h, &n_heaps), BM_SUCCESS);
        ASSERT_EQ(n_heaps, 2u);

        bm_heap_stat_byte_t st0{}, st1{};
        ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st0, 0), BM_SUCCESS);
        ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st1, 1), BM_SUCCESS);
        ASSERT_TRUE(st0.mem_total > 0 && st0.mem_avail == st0.mem_total);
        ASSERT_TRUE(st1.mem_total > 0 && st1.mem_avail == st1.mem_total);

        // Allocate on heap 0 and heap 1, verify 0x7FC0 NaN poison and mmap support
        bm_device_mem_u64_t m0{}, m1{};
        ASSERT_EQ(bm_malloc_device_byte_heap_mask_u64(h, &m0, 1, 8192), BM_SUCCESS);
        ASSERT_EQ(bm_malloc_device_byte_heap_mask_u64(h, &m1, 2, 8192), BM_SUCCESS);
        ASSERT_TRUE(bm_mem_get_device_addr_u64(m0) != bm_mem_get_device_addr_u64(m1));

        unsigned long long vaddr = 0;
        ASSERT_EQ(bm_mem_mmap_device_mem_u64(h, &m0, &vaddr), BM_SUCCESS);
        ASSERT_TRUE(vaddr != 0);
        const auto* u16p = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(vaddr));
        ASSERT_EQ(u16p[0], kSimPoisonBf16);
        ASSERT_EQ(u16p[1023], kSimPoisonBf16);
        ASSERT_EQ(bm_mem_unmap_device_mem_u64(h, reinterpret_cast<void*>(static_cast<uintptr_t>(vaddr)), 8192),
                  BM_SUCCESS);

        bm_free_device_u64(h, m0);
        bm_free_device_u64(h, m1);

        // Confirm zero ION leak
        ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st0, 0), BM_SUCCESS);
        ASSERT_EQ(st0.mem_avail, st0.mem_total);
        bm_dev_free(h);
    }
}

TEST_CASE(topo_single_ep_no_mmap) {
    configure_topo_env("single_ep", "32g", "0");
    int count = 0;
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 1);

    bm_handle_t h = nullptr;
    ASSERT_EQ(bm_dev_request(&h, 0), BM_SUCCESS);
    struct bm_misc_info misc{};
    ASSERT_EQ(bm_get_misc_info(h, &misc), BM_SUCCESS);
    ASSERT_EQ(misc.pcie_soc_mode, 0);
    ASSERT_TRUE(misc.domain_bdf != 0);

    bm_device_mem_u64_t mem{};
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &mem, 4096), BM_SUCCESS);
    unsigned long long vaddr = 0;
    // PCIe EP strictly disallows mmap
    ASSERT_TRUE(bm_mem_mmap_device_mem_u64(h, &mem, &vaddr) != BM_SUCCESS);

    // Host <-> EP DMA s2d/d2s round-trip must succeed
    std::vector<uint32_t> tx(256, 0x12345678u);
    std::vector<uint32_t> rx(256, 0u);
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, mem, tx.data(), 1024, 0), BM_SUCCESS);
    ASSERT_EQ(bm_memcpy_d2s_partial_offset_u64(h, rx.data(), mem, 1024, 0), BM_SUCCESS);
    ASSERT_EQ(rx[0], 0x12345678u);
    ASSERT_EQ(rx[255], 0x12345678u);

    bm_free_device_u64(h, mem);
    bm_dev_free(h);
}

TEST_CASE(topo_dual_c2c_and_dual_pcie) {
    // 1. dual_c2c: bidirectional C2C ports + auto-generated TPU_C2C_INI_DIR
    configure_topo_env("dual_c2c");
    int count = 0;
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 2);
    const char* ini_dir = std::getenv("TPU_C2C_INI_DIR");
    ASSERT_TRUE(ini_dir != nullptr && ini_dir[0] != '\0');

    ASSERT_EQ(tpuRtSetupTopology(), 0);
    std::vector<SimC2cPortInfoV2Abi> mat(4);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);
    ASSERT_EQ(mat[0 * 2 + 1].pcie_link_num, 1u);
    ASSERT_TRUE(mat[0 * 2 + 1].send_port[0] >= 0);
    ASSERT_EQ(mat[1 * 2 + 0].pcie_link_num, 1u);
    ASSERT_TRUE(mat[1 * 2 + 0].send_port[0] >= 0);

    // 2. dual_pcie: no C2C link
    configure_topo_env("dual_pcie");
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 2);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);
    ASSERT_EQ(mat[0 * 2 + 1].pcie_link_num, 0u);
    ASSERT_EQ(mat[0 * 2 + 1].send_port[0], -1);
}

TEST_CASE(topo_quad_pcie_sw_and_cascade) {
    // 1. quad_pcie_sw: 4 EPs, 1-hop star switch matrix
    configure_topo_env("quad_pcie_sw");
    int count = 0;
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 4);

    std::vector<SimC2cPortInfoV2Abi> mat(16);
    ASSERT_EQ(tpuRtSetupTopology(), 0);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);
    for (int i = 0; i < 4; ++i) {
        bm_handle_t h = nullptr;
        ASSERT_EQ(bm_dev_request(&h, i), BM_SUCCESS);
        struct bm_misc_info misc{};
        ASSERT_EQ(bm_get_misc_info(h, &misc), BM_SUCCESS);
        ASSERT_EQ(misc.pcie_soc_mode, 0);
        ASSERT_EQ(misc.domain_bdf, (i + 1) * 0x0100);
        bm_dev_free(h);

        for (int j = 0; j < 4; ++j) {
            const auto& e = mat[static_cast<size_t>(i * 4 + j)];
            ASSERT_EQ(e.chip_num, 4u);
            if (i == j) {
                ASSERT_EQ(e.pcie_link_num, 0u);
            } else {
                const bool is_cw = (((i + 1) & 3) == j);
                ASSERT_EQ(e.pcie_link_num, 1u);
                ASSERT_EQ(e.send_port[0], is_cw ? 1 : 0);
                ASSERT_EQ(e.recv_port[0], is_cw ? 1 : 0);
            }
        }
    }

    // 2. quad_pcie_cascade: 0 <-> 1 <-> 2 <-> 3 adjacency + multi-hop routing
    configure_topo_env("quad_pcie_cascade");
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 4);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);

    const auto cfg = build_topology_config(SimTopoKind::QuadPcieCascade);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const auto& e = mat[static_cast<size_t>(i * 4 + j)];
            const auto& rt = cfg.route(static_cast<size_t>(i), static_cast<size_t>(j));
            const int dist = (i > j) ? (i - j) : (j - i);
            ASSERT_EQ(rt.hop_count, static_cast<uint32_t>(dist));
            if (dist == 1) {
                ASSERT_EQ(e.pcie_link_num, 1u);
                ASSERT_TRUE(e.send_port[0] >= 0);
            } else {
                ASSERT_EQ(e.pcie_link_num, 0u);
                ASSERT_EQ(e.send_port[0], -1);
            }
        }
    }
    ASSERT_EQ(cfg.route(0, 3).path_hops.size(), 3u);
    ASSERT_EQ(cfg.route(0, 3).path_hops[0], 0);
    ASSERT_EQ(cfg.route(0, 3).path_hops[1], 1);
    ASSERT_EQ(cfg.route(0, 3).path_hops[2], 2);
}

} // namespace

int main() {
    return test_fw::run_all("test_sim_topologies");
}
