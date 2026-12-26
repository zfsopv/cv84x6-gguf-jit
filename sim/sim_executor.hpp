#pragma once

#include "cuda/sim_cuda_backend.hpp"
#include "sim_isa_decode.hpp"
#include "sim_memory.hpp"
#include "sim_profile.hpp"
#include "sim_timing.hpp"
#include "sim_topology.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cv84x6::sim {

struct SimExecStats {
    uint64_t bdc_executed = 0;
    uint64_t gdma_executed = 0;
    uint64_t cdma_executed = 0;
    uint64_t msg_sync_barriers = 0;
    uint64_t dma_bytes_read = 0;
    uint64_t dma_bytes_written = 0;
    uint64_t cuda_offloads = 0;
};

struct SimExecResult {
    bool ok = false;
    std::string error;
    SimExecStats stats;
    LaunchTimingSample timing;
};

// Decoded stream cache entry keyed by (phys_addr, byte_size, ion_generation)
struct StreamCacheKey {
    uint64_t phys_addr = 0;
    uint32_t byte_size = 0;
    uint64_t generation = 0;
    bool operator==(const StreamCacheKey& o) const noexcept {
        return phys_addr == o.phys_addr && byte_size == o.byte_size && generation == o.generation;
    }
};

struct StreamCacheKeyHash {
    size_t operator()(const StreamCacheKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.phys_addr);
        h ^= std::hash<uint32_t>{}(k.byte_size) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.generation) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

class SimStreamCache {
public:
    std::shared_ptr<const std::vector<SimDecodedBdc>> get_or_decode_bdc(
        const VirtualIonPool& ion, uint64_t phys_addr, uint32_t byte_size, std::string& err,
        bool* out_is_dynamic_recompile = nullptr);

    std::shared_ptr<const std::vector<SimDecodedGdma>> get_or_decode_gdma(
        const VirtualIonPool& ion, uint64_t phys_addr, uint32_t byte_size, std::string& err,
        bool* out_is_dynamic_recompile = nullptr);

    void clear();

private:
    std::mutex mu_;
    std::unordered_map<StreamCacheKey, std::shared_ptr<const std::vector<SimDecodedBdc>>, StreamCacheKeyHash> bdc_cache_;
    std::unordered_map<StreamCacheKey, std::shared_ptr<const std::vector<SimDecodedGdma>>, StreamCacheKeyHash> gdma_cache_;
    std::unordered_map<uint64_t, uint64_t> last_alloc_gen_;
};

// Full-chip and multi-chip CV84X6 ISA execution engine.
// Supports FullCuda, FullCpu, and TimingOnly modes, strict DDR/LMEM bounds checking,
// 0x7FC0 NaN poisoning, and synchronized 2-chip / 4-chip CDMA collectives.
class SimIsaExecutor {
public:
    SimIsaExecutor(SimExecMode exec_mode, bool poison_lmem,
                   SimCudaBackend* cuda, SimTimingEngine* timing);

    void set_exec_mode(SimExecMode m) noexcept { exec_mode_ = m; }
    void set_poison_lmem(bool en) noexcept { poison_lmem_ = en; }
    void set_cuda_mm2_threshold(uint64_t macs) noexcept { cuda_mm2_threshold_ = macs; }

    SimExecResult execute_single_chip(
        int dev_id,
        VirtualIonPool& ion,
        SimStreamCache& cache,
        const MultiFullnetRequest& req);

    SimExecResult execute_multi_chip_sccl(
        const std::vector<int>& dev_ids,
        const std::vector<VirtualIonPool*>& ions,
        const std::vector<SimStreamCache*>& caches,
        const std::vector<MultiFullnetRequest>& reqs);

private:
    SimExecMode exec_mode_ = SimExecMode::FullCuda;
    bool poison_lmem_ = false;
    SimCudaBackend* cuda_ = nullptr;
    SimTimingEngine* timing_ = nullptr;
    uint64_t cuda_mm2_threshold_ = 262144ULL;
};

} // namespace cv84x6::sim
