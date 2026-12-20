#pragma once

#include "cv84x6/jit_ops.hpp"

#include <algorithm>

namespace cv84x6::detail {

// The input indices are absolute cells in the unified cache. Runs index the
// local token pack, including when a mixed batch visits cells out of order.
template<class CellAt>
std::vector<KvWriteRun> kv_write_runs(uint32_t rows, CellAt cell_at) {
    std::vector<KvWriteRun> runs;
    for (uint32_t first = 0; first < rows;) {
        const auto cell = static_cast<uint64_t>(cell_at(first));
        uint32_t end = first + 1;
        while (end < rows && static_cast<uint64_t>(cell_at(end)) == cell + (end - first)) ++end;
        runs.push_back({first, end - first, cell});
        first = end;
    }
    return runs;
}

// This specialization is for an exact, contiguous causal suffix ending
// at the bucket boundary. Prefix sharing, image spans and nonzero attention
// biases must keep their supplied masks. nullptr denotes the implicit mask.
inline bool causal_suffix(uint32_t rows, uint64_t cell, uint32_t bucket,
                          const uint16_t* mask, uint32_t stride) {
    if (rows <= 1 || rows > bucket || cell != bucket - rows) return false;
    if (!mask) return true;
    if (stride < bucket) return false;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t end = bucket - rows + r + 1;
        uint32_t mismatch = 0;
        for (uint32_t c = 0; c < end; ++c) mismatch |= mask[c];
        for (uint32_t c = end; c < bucket; ++c) mismatch |= mask[c] ^ 0xfc00u; // FP16 -inf
        if (mismatch) return false;
        mask += stride;
    }
    return true;
}

// Match fill_mask_rows_for_tokens' FP16 -inf to FP32 conversion.
inline void fill_diagonal_mask(float* out) {
    constexpr auto tile = GqaAttentionConfig::kMaskTile;
    for (uint32_t r = 0; r < tile; ++r, out += tile) {
        std::fill_n(out, r + 1u, 0.0f);
        std::fill(out + r + 1u, out + tile, -1e9f);
    }
}

} // namespace cv84x6::detail
