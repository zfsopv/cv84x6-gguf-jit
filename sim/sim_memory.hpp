#pragma once

#include "sim_topology.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cv84x6::sim {

// Quiet NaN poison pattern (0x7FC0 in BF16 and 0x7FC07FC0 in FP32).
constexpr uint16_t kSimPoisonBf16 = 0x7FC0u;
constexpr uint32_t kSimPoisonU32 = 0x7FC07FC0u;

inline void fill_sim_nan_poison(uint8_t* dst, size_t bytes) noexcept {
    const uint32_t pat = kSimPoisonU32;
    size_t i = 0;
    for (; i + 4u <= bytes; i += 4u) {
        std::memcpy(dst + i, &pat, 4u);
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>((i & 1u) ? 0x7Fu : 0xC0u);
    }
}

struct VirtualIonAlloc {
    uint64_t phys_addr = 0;
    uint64_t size_bytes = 0;
    uint32_t heap_id = 0;
    uint64_t generation = 0; // Incremented on any host/DMA write to invalidate decoded cmd caches
    std::array<uint64_t, 16> seen_write_offs{};
    uint32_t seen_write_cnt = 0;
    mutable std::array<uint64_t, 16> seen_read_offs{};
    mutable uint32_t seen_read_cnt = 0;
    mutable bool is_cmd_buf = false;
    bool mapped = false;
    std::vector<uint8_t> host_mem;
};

struct VirtualHeapRuntime {
    uint32_t heap_id = 0;
    uint64_t base_addr = 0;
    uint64_t total_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t peak_used_bytes = 0;
    // Free-list of [start, length] address intervals for reusable allocation without address exhaustion.
    std::map<uint64_t, uint64_t> free_blocks;
};

// Thread-safe virtual ION memory manager for one simulated CV84X6 chip.
// Allocates backing host memory lazily per bm_malloc_device_byte*_u64 call,
// enforces strict bounds checks, supports multi-heap (TPU heap 0 + VPP heap 1),
// cached mmap + coherency tracking, and optional 0x7FC0 NaN poisoning.
class VirtualIonPool {
public:
    explicit VirtualIonPool(const VirtualDeviceSpec& spec, bool poison_nan = false);

    bool alloc(uint64_t size_bytes, uint32_t heap_mask,
               uint64_t& out_phys_addr, uint32_t& out_heap_id);
    bool free(uint64_t phys_addr);

    bool write(uint64_t phys_addr, const void* src, uint64_t size_bytes, bool* out_repeated = nullptr);
    bool read(uint64_t phys_addr, void* dst, uint64_t size_bytes, bool* out_repeated = nullptr) const;
    bool copy_d2d(uint64_t dst_phys, uint64_t src_phys, uint64_t size_bytes);
    bool memset_dev(uint64_t phys_addr, int value, uint64_t size_bytes);

    bool mmap_addr(uint64_t phys_addr, uint64_t& out_vaddr);
    bool unmap_vaddr(void* vaddr, uint64_t size_bytes);
    bool flush_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes, bool* out_repeated = nullptr);
    bool invalidate_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes, bool* out_repeated = nullptr) const;

    // Resolve a physical ION range [phys_addr, phys_addr + size_bytes) to a direct host pointer.
    // Returns false and populates err on any out-of-bounds or unmapped access.
    bool resolve(uint64_t phys_addr, uint64_t size_bytes, bool is_write,
                 uint8_t*& out_ptr, uint64_t* out_generation, std::string& err,
                 uint64_t* out_alloc_base = nullptr) const;

    // Resolve the contiguous backing slice starting at phys_addr (for lock-free per-launch Tag caching).
    bool resolve_slice(uint64_t phys_addr, uint8_t*& out_ptr, uint64_t& out_avail_bytes) const;

    uint32_t total_heaps() const noexcept { return static_cast<uint32_t>(heaps_.size()); }
    bool query_heap_stat(uint32_t heap_id, uint64_t& total_bytes, uint64_t& avail_bytes,
                         uint64_t& used_bytes, uint64_t& start_addr) const;
    uint64_t total_used_bytes() const;
    uint64_t total_peak_bytes() const;
    bool supports_mmap() const noexcept { return supports_mmap_; }
    void set_poison_nan(bool en) noexcept { poison_nan_ = en; }
    bool poison_nan() const noexcept { return poison_nan_; }

private:
    VirtualIonAlloc* find_alloc_locked(uint64_t phys_addr) const;

    mutable std::mutex mu_;
    bool supports_mmap_ = true;
    bool poison_nan_ = false;
    uint64_t next_gen_ = 1u;
    std::vector<VirtualHeapRuntime> heaps_;
    // Ordered by base phys_addr for O(log N) interval lookup via upper_bound.
    std::map<uint64_t, std::unique_ptr<VirtualIonAlloc>> allocs_;
    std::unordered_map<uintptr_t, uint64_t> vaddr_to_phys_;
};

} // namespace cv84x6::sim
