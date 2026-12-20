#pragma once

#include "cv84x6/runtime.hpp"

#include <array>
#include <cstring>
#include <limits>

namespace cv84x6::detail {

// One immutable, single-group program. Offsets are independent of ION, so a
// request can be rebound without patching the BDC/GDMA streams themselves.
struct StaticProgramLayout {
    MultiFullnetRequest request;
    size_t bytes = 0;

    explicit StaticProgramLayout(const MultiCoreCmdBuffer& cmd) {
        auto place = [&](size_t len) {
            if (len > UINT32_MAX) throw std::length_error("command exceeds firmware byte count");
            const size_t offset = bytes;
            // Match the alignment of independent ION allocations, including for
            // cores which have no work other than the final synchronization.
            constexpr size_t page = 4096;
            if (std::numeric_limits<size_t>::max() - bytes < len ||
                std::numeric_limits<size_t>::max() - bytes - len < page) {
                throw std::length_error("command layout exceeds address space");
            }
            bytes += len ? ((len + page - 1) / page) * page : page;
            return offset;
        };
        request.num_cores = cmd.num_cores();
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            const auto& core = cmd.core(c);
            request.bdc_cmd_addrs[c] = place(core.bdc_size());
            request.gdma_cmd_addrs[c] = place(core.gdma_size());
            request.cmd_groups[c].push_back({
                static_cast<int32_t>(core.bdc_cmd_count()), static_cast<int32_t>(core.gdma_cmd_count()),
                static_cast<uint32_t>(core.bdc_size()), static_cast<uint32_t>(core.gdma_size())});
        }
    }

    void copy_to(const MultiCoreCmdBuffer& cmd, uint8_t* dst) const {
        for (uint32_t c = 0; c < request.num_cores; ++c) {
            const auto& core = cmd.core(c);
            if (core.bdc_size()) std::memcpy(dst + request.bdc_cmd_addrs[c], core.bdc_data(), core.bdc_size());
            if (core.gdma_size()) std::memcpy(dst + request.gdma_cmd_addrs[c], core.gdma_data(), core.gdma_size());
        }
    }
};

#ifdef CV84X6_ENABLE_BMLIB
struct StaticProgram {
    IonBuffer storage;
    MultiFullnetRequest request;

    static StaticProgram upload(BareRuntime& rt, const MultiCoreCmdBuffer& cmd, bool allow_map) {
        if (rt.num_cores() != cmd.num_cores()) throw std::invalid_argument("program core count mismatch");
        StaticProgramLayout layout(cmd);
        StaticProgram prog;
        prog.storage = rt.alloc_ion(layout.bytes);
        auto* dst = allow_map ? static_cast<uint8_t*>(prog.storage.map()) : nullptr;
        if (dst) {
            layout.copy_to(cmd, dst);
            prog.storage.flush(0, layout.bytes);
            prog.storage.unmap();
        } else {
            std::vector<uint8_t> tmp(layout.bytes);
            layout.copy_to(cmd, tmp.data());
            prog.storage.upload(tmp.data(), tmp.size());
        }
        prog.request = std::move(layout.request);
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            prog.request.bdc_cmd_addrs[c] += prog.storage.device_addr();
            prog.request.gdma_cmd_addrs[c] += prog.storage.device_addr();
        }
        return prog;
    }
};
#endif

} // namespace cv84x6::detail
