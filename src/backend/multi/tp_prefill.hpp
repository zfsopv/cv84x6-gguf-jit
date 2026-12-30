// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cv84x6/ggml_graph_plan.hpp"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace cv84x6::backend {

// The peer must issue the same CDMA rounds, including the short tail.
// Uneven K or different quantization can change the N tile on one rank.
inline bool tp_same_projection_tiles(const MatchedLlmGraph& a, const MatchedLlmGraph& b) {
    if (a.hidden_size != b.hidden_size || a.layers.size() != b.layers.size()) return false;
    auto same_weight = [](const ggml_tensor* left, const ggml_tensor* right) {
        return left && right && left->type == right->type &&
               left->ne[0] == right->ne[0] && left->ne[1] == right->ne[1];
    };
    for (size_t i = 0; i < a.layers.size(); ++i) {
        const auto& x = a.layers[i];
        const auto& y = b.layers[i];
        if (x.ffn_post_norm_w || y.ffn_post_norm_w || x.out_scale || y.out_scale ||
            x.has_gated_ple || y.has_gated_ple || x.is_gdn != y.is_gdn ||
            x.ffn_size != y.ffn_size || !same_weight(x.w_down, y.w_down))
            return false;
        if (x.is_gdn) {
            if (x.gdn_num_v_heads != y.gdn_num_v_heads || x.gdn_head_dim != y.gdn_head_dim ||
                !same_weight(x.gdn_wout, y.gdn_wout)) return false;
        } else if (x.n_heads != y.n_heads || x.head_dim != y.head_dim ||
                   bool(x.wo_b) != bool(y.wo_b) || !same_weight(x.wo, y.wo)) {
            return false;
        }
    }
    return true;
}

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
