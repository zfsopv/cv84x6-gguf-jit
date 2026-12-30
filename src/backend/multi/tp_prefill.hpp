// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace cv84x6::backend {

// Both a contiguous strip and an equal-length slice of several streams
// enumerate token rows in increasing order. The output selection can be
// permuted or repeated. Preserve its original destination row in both cases.
using TpOutputRows = std::vector<std::pair<uint32_t, uint32_t>>;

inline TpOutputRows tp_prefill_output_rows(const std::vector<uint32_t>& tokens,
                                           const std::vector<int32_t>& selected) {
    TpOutputRows rows;
    for (uint32_t i = 0; i < selected.size(); ++i) {
        const auto token = static_cast<uint32_t>(selected[i]);
        const auto it = std::lower_bound(tokens.begin(), tokens.end(), token);
        if (it != tokens.end() && *it == token) {
            rows.emplace_back(static_cast<uint32_t>(it - tokens.begin()), i);
        }
    }
    return rows;
}

} // namespace cv84x6::backend
