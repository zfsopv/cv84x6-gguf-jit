#pragma once

#include "cuda/sim_cuda_backend.hpp"
#include "sim_isa_decode.hpp"
#include "sim_memory.hpp"
#include "sim_profile.hpp"
#include "sim_timing.hpp"
#include "sim_topology.hpp"

#include <array>
#include <atomic>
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

// Keep only the last successfully decoded version of each stream. Multiple
// streams may share one allocation; a reused address starts a new lifetime.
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
    template<class T>
    struct Entry {
        uint64_t allocation_id, generation;
        uint32_t bytes;
        std::shared_ptr<const std::vector<T>> commands;
    };
    template<class T>
    using Cache = std::unordered_map<uint64_t, Entry<T>>;
    template<class T, class Decoder>
    std::shared_ptr<const std::vector<T>> lookup(
        Cache<T>& cache, Decoder decode, const VirtualIonPool& ion, uint64_t address,
        uint32_t bytes, std::string& err, bool* dynamic);

    std::mutex mu_;
    Cache<SimDecodedBdc> bdc_cache_;
    Cache<SimDecodedGdma> gdma_cache_;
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
    std::atomic<uint64_t> router_seq_{1}, multi_router_seq_{1};
    uint64_t cuda_mm2_threshold_ = 262144ULL;
};

} // namespace cv84x6::sim
