#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cv84x6::detail {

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

} // namespace cv84x6::detail
