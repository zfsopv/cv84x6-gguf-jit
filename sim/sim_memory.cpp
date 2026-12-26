#include "sim_memory.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>

namespace cv84x6::sim {

namespace {

constexpr uint64_t kIonAlignBytes = 4096ULL;

uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return ((v + a - 1ULL) / a) * a;
}

void coalesce_free_block(std::map<uint64_t, uint64_t>& free_blocks,
                         uint64_t addr, uint64_t len) {
    if (len == 0) return;
    auto it = free_blocks.upper_bound(addr);
    // Merge with previous block if adjacent
    if (it != free_blocks.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == addr) {
            addr = prev->first;
            len += prev->second;
            free_blocks.erase(prev);
        }
    }
    // Merge with next block if adjacent
    if (it != free_blocks.end() && addr + len == it->first) {
        len += it->second;
        free_blocks.erase(it);
    }
    free_blocks[addr] = len;
}

} // namespace

VirtualIonPool::VirtualIonPool(const VirtualDeviceSpec& spec, bool poison_nan)
    : supports_mmap_(spec.is_soc), poison_nan_(poison_nan) {
    heaps_.reserve(spec.heaps.size());
    for (const auto& h : spec.heaps) {
        VirtualHeapRuntime rt;
        rt.heap_id = h.heap_id;
        rt.base_addr = h.base_phys_addr;
        rt.total_bytes = h.total_bytes;
        rt.used_bytes = 0;
        rt.peak_used_bytes = 0;
        rt.free_blocks[h.base_phys_addr] = h.total_bytes;
        heaps_.push_back(std::move(rt));
    }
}

VirtualIonAlloc* VirtualIonPool::find_alloc_locked(uint64_t phys_addr) const {
    if (allocs_.empty()) return nullptr;
    auto it = allocs_.upper_bound(phys_addr);
    if (it == allocs_.begin()) return nullptr;
    --it;
    VirtualIonAlloc* a = it->second.get();
    if (phys_addr >= a->phys_addr && (phys_addr - a->phys_addr) < a->size_bytes) {
        return a;
    }
    return nullptr;
}

bool VirtualIonPool::alloc(uint64_t size_bytes, uint32_t heap_mask,
                           uint64_t& out_phys_addr, uint32_t& out_heap_id) {
    if (size_bytes == 0) return false;
    const uint64_t aligned_sz = align_up_u64(size_bytes, kIonAlignBytes);

    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t eff_mask = (heap_mask == 0u) ? 0xFFFFFFFFu : heap_mask;

    for (auto& heap : heaps_) {
        if ((eff_mask & (1u << heap.heap_id)) == 0u) continue;
        // First-fit search in free_blocks
        for (auto it = heap.free_blocks.begin(); it != heap.free_blocks.end(); ++it) {
            if (it->second >= aligned_sz) {
                const uint64_t base = it->first;
                const uint64_t rem = it->second - aligned_sz;
                heap.free_blocks.erase(it);
                if (rem > 0) {
                    heap.free_blocks[base + aligned_sz] = rem;
                }

                auto alloc_obj = std::make_unique<VirtualIonAlloc>();
                alloc_obj->phys_addr = base;
                alloc_obj->size_bytes = aligned_sz;
                alloc_obj->heap_id = heap.heap_id;
                alloc_obj->generation = next_gen_++;
                alloc_obj->host_mem.resize(static_cast<size_t>(aligned_sz), 0);
                if (poison_nan_) {
                    fill_sim_nan_poison(alloc_obj->host_mem.data(), alloc_obj->host_mem.size());
                }

                heap.used_bytes += aligned_sz;
                heap.peak_used_bytes = std::max(heap.peak_used_bytes, heap.used_bytes);
                allocs_[base] = std::move(alloc_obj);
                out_phys_addr = base;
                out_heap_id = heap.heap_id;
                return true;
            }
        }
    }
    return false;
}

bool VirtualIonPool::free(uint64_t phys_addr) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(phys_addr);
    if (it == allocs_.end()) return false;
    VirtualIonAlloc* a = it->second.get();
    if (a->mapped) {
        vaddr_to_phys_.erase(reinterpret_cast<uintptr_t>(a->host_mem.data()));
        a->mapped = false;
    }
    for (auto& heap : heaps_) {
        if (heap.heap_id == a->heap_id) {
            heap.used_bytes = (heap.used_bytes >= a->size_bytes) ? (heap.used_bytes - a->size_bytes) : 0ULL;
            coalesce_free_block(heap.free_blocks, a->phys_addr, a->size_bytes);
            break;
        }
    }
    allocs_.erase(it);
    return true;
}

bool VirtualIonPool::write(uint64_t phys_addr, const void* src, uint64_t size_bytes, bool* out_repeated) {
    if (out_repeated) *out_repeated = false;
    if (size_bytes == 0) return true;
    if (!src) return false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) return false;
    std::memcpy(a->host_mem.data() + off, src, static_cast<size_t>(size_bytes));
    a->generation = next_gen_++;
    bool rep = false;
    for (uint32_t i = 0; i < a->seen_write_cnt; ++i) {
        if (a->seen_write_offs[i] == off) { rep = true; break; }
    }
    if (!rep && a->seen_write_cnt < a->seen_write_offs.size()) {
        a->seen_write_offs[a->seen_write_cnt++] = off;
    }
    if (out_repeated) *out_repeated = rep && !a->is_cmd_buf;
    return true;
}

bool VirtualIonPool::read(uint64_t phys_addr, void* dst, uint64_t size_bytes, bool* out_repeated) const {
    if (out_repeated) *out_repeated = false;
    if (size_bytes == 0) return true;
    if (!dst) return false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) return false;
    std::memcpy(dst, a->host_mem.data() + off, static_cast<size_t>(size_bytes));
    bool rep = false;
    for (uint32_t i = 0; i < a->seen_read_cnt; ++i) {
        if (a->seen_read_offs[i] == off) { rep = true; break; }
    }
    if (!rep && a->seen_read_cnt < a->seen_read_offs.size()) {
        a->seen_read_offs[a->seen_read_cnt++] = off;
    }
    if (out_repeated) *out_repeated = rep;
    return true;
}

bool VirtualIonPool::copy_d2d(uint64_t dst_phys, uint64_t src_phys, uint64_t size_bytes) {
    if (size_bytes == 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* dst_a = find_alloc_locked(dst_phys);
    VirtualIonAlloc* src_a = find_alloc_locked(src_phys);
    if (!dst_a || !src_a) return false;
    const uint64_t dst_off = dst_phys - dst_a->phys_addr;
    const uint64_t src_off = src_phys - src_a->phys_addr;
    if (size_bytes > dst_a->size_bytes - dst_off || size_bytes > src_a->size_bytes - src_off) {
        return false;
    }
    std::memmove(dst_a->host_mem.data() + dst_off,
                 src_a->host_mem.data() + src_off,
                 static_cast<size_t>(size_bytes));
    dst_a->generation = next_gen_++;
    return true;
}

bool VirtualIonPool::memset_dev(uint64_t phys_addr, int value, uint64_t size_bytes) {
    if (size_bytes == 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) return false;
    std::memset(a->host_mem.data() + off, value, static_cast<size_t>(size_bytes));
    a->generation = next_gen_++;
    return true;
}

bool VirtualIonPool::mmap_addr(uint64_t phys_addr, uint64_t& out_vaddr) {
    if (!supports_mmap_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    uint8_t* ptr = a->host_mem.data() + off;
    a->mapped = true;
    vaddr_to_phys_[reinterpret_cast<uintptr_t>(a->host_mem.data())] = a->phys_addr;
    out_vaddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    return true;
}

bool VirtualIonPool::unmap_vaddr(void* vaddr, uint64_t size_bytes) {
    (void)size_bytes;
    if (!vaddr) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = vaddr_to_phys_.find(reinterpret_cast<uintptr_t>(vaddr));
    if (it != vaddr_to_phys_.end()) {
        auto ait = allocs_.find(it->second);
        if (ait != allocs_.end()) {
            ait->second->mapped = false;
        }
        vaddr_to_phys_.erase(it);
    }
    return true;
}

bool VirtualIonPool::flush_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes, bool* out_repeated) {
    if (out_repeated) *out_repeated = false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t base_off = phys_addr - a->phys_addr;
    if (offset > a->size_bytes - base_off || size_bytes > a->size_bytes - base_off - offset) {
        return false;
    }
    // Host wrote through mmap: bump generation so cached decoded command streams re-decode.
    a->generation = next_gen_++;
    const uint64_t key_off = base_off + offset;
    bool rep = false;
    for (uint32_t i = 0; i < a->seen_write_cnt; ++i) {
        if (a->seen_write_offs[i] == key_off) { rep = true; break; }
    }
    if (!rep && a->seen_write_cnt < a->seen_write_offs.size()) {
        a->seen_write_offs[a->seen_write_cnt++] = key_off;
    }
    if (out_repeated) *out_repeated = rep && !a->is_cmd_buf;
    return true;
}

bool VirtualIonPool::invalidate_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes, bool* out_repeated) const {
    if (out_repeated) *out_repeated = false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t base_off = phys_addr - a->phys_addr;
    if (offset > a->size_bytes - base_off || size_bytes > a->size_bytes - base_off - offset) {
        return false;
    }
    const uint64_t key_off = base_off + offset;
    bool rep = false;
    for (uint32_t i = 0; i < a->seen_read_cnt; ++i) {
        if (a->seen_read_offs[i] == key_off) { rep = true; break; }
    }
    if (!rep && a->seen_read_cnt < a->seen_read_offs.size()) {
        a->seen_read_offs[a->seen_read_cnt++] = key_off;
    }
    if (out_repeated) *out_repeated = rep;
    return true;
}

bool VirtualIonPool::resolve(uint64_t phys_addr, uint64_t size_bytes, bool is_write,
                             uint8_t*& out_ptr, uint64_t* out_generation, std::string& err,
                             uint64_t* out_alloc_base) const {
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) {
        std::ostringstream oss;
        oss << "Virtual ION " << (is_write ? "write" : "read")
            << " to unallocated phys_addr=0x" << std::hex << phys_addr
            << " len=" << std::dec << size_bytes;
        err = oss.str();
        return false;
    }
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) {
        std::ostringstream oss;
        oss << "Virtual ION OOB " << (is_write ? "write" : "read")
            << " phys_addr=0x" << std::hex << phys_addr
            << " off=" << std::dec << off
            << " len=" << size_bytes
            << " alloc_size=" << a->size_bytes;
        err = oss.str();
        return false;
    }
    out_ptr = a->host_mem.data() + off;
    if (out_generation) *out_generation = a->generation;
    if (out_alloc_base) {
        *out_alloc_base = a->phys_addr;
        a->is_cmd_buf = true;
    }
    return true;
}

bool VirtualIonPool::resolve_slice(uint64_t phys_addr, uint8_t*& out_ptr, uint64_t& out_avail_bytes) const {
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    out_ptr = a->host_mem.data() + off;
    out_avail_bytes = a->size_bytes - off;
    return true;
}

bool VirtualIonPool::query_heap_stat(uint32_t heap_id, uint64_t& total_bytes, uint64_t& avail_bytes,
                                     uint64_t& used_bytes, uint64_t& start_addr) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& h : heaps_) {
        if (h.heap_id == heap_id) {
            total_bytes = h.total_bytes;
            used_bytes = h.used_bytes;
            avail_bytes = (h.total_bytes >= h.used_bytes) ? (h.total_bytes - h.used_bytes) : 0ULL;
            start_addr = h.base_addr;
            return true;
        }
    }
    return false;
}

uint64_t VirtualIonPool::total_used_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t s = 0;
    for (const auto& h : heaps_) s += h.used_bytes;
    return s;
}

uint64_t VirtualIonPool::total_peak_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t s = 0;
    for (const auto& h : heaps_) s += h.peak_used_bytes;
    return s;
}

} // namespace cv84x6::sim
