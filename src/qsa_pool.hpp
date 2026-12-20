#pragma once

#include "cv84x6/jit_qwen4_primitives.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cv84x6::detail {

// KV writeback finishes before selection. Each group now reads the same
// archive and writes disjoint query rows. Reorder whole groups to reuse a
// plan, never cells within a group. A partly filled last group stays intact.
struct QsaBatch {
    uint32_t first;
    uint32_t count;
    uint32_t width;
    bool indexed;
};

inline std::vector<QsaBatch> batch_qsa_groups(std::vector<QsaGroupSelection>& groups,
                                               uint32_t full_width, bool combine) {
    auto width = [=](const QsaGroupSelection& g) {
        return g.n_sel_aligned < (full_width * 3u) / 4u ? g.n_sel_aligned : full_width;
    };
    if (combine) {
        std::sort(groups.begin(), groups.end(), [&](const auto& a, const auto& b) {
            if (width(a) != width(b)) return width(a) < width(b);
            if (a.tok_count != b.tok_count) return a.tok_count < b.tok_count;
            return a.tok_begin < b.tok_begin;
        });
    }
    std::vector<QsaBatch> batches;
    for (uint32_t i = 0; i < groups.size();) {
        const auto w = width(groups[i]);
        uint32_t count = 1;
        while (combine && count < 4 && i + count < groups.size() &&
               width(groups[i + count]) == w && groups[i + count].tok_count == groups[i].tok_count) {
            ++count;
        }
        // Restrict the cache to three variants for a given shape.
        if (count == 3) count = 2;
        batches.push_back({i, count, w, w != full_width});
        i += count;
    }
    return batches;
}

// The same pool cell can appear more than once, including in the padded
// tail. Require every referenced row to be independent of the pending write.
inline bool qsa_pool_settled(const std::vector<int32_t>& cells, const std::vector<int64_t>& writes) {
    if (writes.size() > 8u) return false;
    return std::none_of(writes.begin(), writes.end(), [&](int64_t cell) {
        return std::find(cells.begin(), cells.end(), cell) != cells.end();
    });
}

struct PoolUpdate {
    size_t begin;
    size_t end;
};

// Device row p stores the pooled key for cells[p], followed by zero padding.
// A repeated cell id does not imply a hit if its pooled value was rewritten.
// Include all aliases, including dummy cells, and coalesce into one upload.
inline PoolUpdate qsa_pool_update(const std::vector<int32_t>& previous,
                                  const std::vector<int32_t>& cells,
                                  const std::vector<int64_t>& rewritten,
                                  size_t padded_rows) {
    // On shrink also clear the visible padding. A large rewrite is cheaper
    // to stream than to probe once per changed id and row.
    if (previous.empty() || previous.size() > cells.size() || rewritten.size() > 8u) {
        return {0, padded_rows};
    }
    auto unchanged = [&](size_t i) {
        return previous[i] == cells[i] &&
               std::find(rewritten.begin(), rewritten.end(), cells[i]) == rewritten.end();
    };
    size_t first = 0;
    while (first < previous.size() && unchanged(first)) ++first;
    size_t last = cells.size();
    if (last == previous.size()) {
        while (last > first && unchanged(last - 1)) --last;
    }
    // Growth can expose old contents above the previous padded length.
    return {first, previous.size() == cells.size() ? last : padded_rows};
}

// Split only between groups. Keep the same top-K, ties, sorted cells and
// membership mask as the serial implementation, including the partial tail.
inline std::vector<QsaGroupSelection> select_qsa_groups(
    WorkerPool& workers, const float* scores, const int32_t* pool, const int32_t* tail,
    uint32_t rows, uint32_t pools, uint32_t kpool, uint32_t top_k,
    uint32_t capacity, uint32_t group_size) {
    if (!group_size || rows / group_size < 4u || !pools || !scores || !tail || kpool < 2u) {
        return qsa_select_top_k_groups(scores, pool, tail, rows, pools, kpool, top_k, capacity, group_size);
    }
    const size_t count = 1 + (rows - 1u) / group_size;
    std::vector<QsaGroupSelection> result(count);
    workers.parallel_for(count, 2u, [&](size_t begin, size_t end) {
        const size_t first = begin * group_size;
        const size_t last = std::min<size_t>(rows, end * group_size);
        auto part = qsa_select_top_k_groups(scores + first * pools, pool, tail + first * (kpool - 1u),
            static_cast<uint32_t>(last - first), pools, kpool, top_k, capacity, group_size);
        for (auto& gs : part) {
            gs.tok_begin += static_cast<uint32_t>(first);
            result[begin++] = std::move(gs);
        }
    });
    return result;
}

} // namespace cv84x6::detail
