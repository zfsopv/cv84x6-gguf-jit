#pragma once

#include "cv84x6/jit_layer.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

namespace cv84x6::detail {

// A layer's DMA descriptors refer to a logical slot and role. A projection
// uses one slot twice (weights and scales). Preserve tags for multi-stream KV.
struct LayerBindings {
    static LayerBindings attention(const LayerWeightOffsets&, uint64_t k, uint64_t v);
    static LayerBindings recurrent(const LayerWeightOffsets&, uint64_t conv, uint64_t rec);

    void set(PatchRole role, uint8_t tag, uint64_t offset, LayerPatchSlot slot) {
        entries.at(index(role, slot)) = {offset, role, tag};
    }

    bool operator==(const LayerBindings& other) const { return entries == other.entries; }

    // Read relative offsets from the immutable template, never from a previously
    // patched image. The caller has copied this core's bytes to dst.
    size_t apply(const CoreCmdStream& core, uint8_t* dst) const {
        size_t count = 0;
        for (const auto& s : core.patch_slots()) {
            if (s.role == PatchRole::None || s.slot_id > kSlotGdnSpgb) continue;
            const auto& e = entries[index(s.role, s.slot_id)];
            if (e.role != s.role) continue;
            if (size_t(s.gdma_byte_offset) + DmaTensorDesc::kSize > core.gdma_size())
                throw std::out_of_range("invalid layer patch offset");
            const uint8_t tag = e.tag == kKeepExistingTag ? extract_tag(s.base_addr45) : e.tag;
            const uint64_t addr = make_tagged_addr(tag, extract_offset(s.base_addr45) + e.offset);
            // The two tagged address fields occupy the low 45 bits of
            // separate words. Keep the upper bits and avoid a byte loop.
            const size_t bit = s.is_dst ? DmaTensorDesc::kDstAddrBitOffset : DmaTensorDesc::kSrcAddrBitOffset;
            auto* field = dst + s.gdma_byte_offset + bit / 8u;
            uint64_t word;
            std::memcpy(&word, field, sizeof(word));
            word = (word & ~kAddrMask45) | addr;
            std::memcpy(field, &word, sizeof(word));
            ++count;
        }
        return count;
    }

    size_t apply(MultiCoreCmdBuffer& cmd) const {
        size_t total = 0;
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            auto& core = cmd.core(c);
            total += apply(core, core.mutable_gdma_bytes().data());
        }
        return total;
    }

private:
    struct Entry {
        uint64_t offset;
        PatchRole role;
        uint8_t tag;
        bool operator==(const Entry& other) const {
            return offset == other.offset && role == other.role && tag == other.tag;
        }
    };
    static size_t index(PatchRole role, uint32_t slot) {
        return size_t(slot) * 2 + (role == PatchRole::ScaleZp);
    }
    std::array<Entry, (kSlotGdnSpgb + 1) * 2> entries{};
};

} // namespace cv84x6::detail
