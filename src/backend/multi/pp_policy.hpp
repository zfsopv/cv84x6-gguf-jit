#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

// Pure PP micro-chunk selection policy (host unit-testable, zero hardware dependency).
// - When `inter_ubatch_async` is true (non-output prefill ubatch overlapping across calls),
//   keep larger chunks so MoE 256-expert weights are not re-scanned needlessly while Stage 0
//   and Stage 1 already overlap across consecutive ubatches!
// - When single-ubatch (n_out > 0 and Stage 1 idle), balance pipeline bubble 1/(K+1) against
//   per-expert weight scan count (C=512 at M=2048 -> K=4; C=1024 at M>=4096 -> K=4..8).
inline uint32_t choose_pp_micro_chunk_policy(uint32_t M,
                                             bool is_moe,
                                             bool is_hc,
                                             bool inter_ubatch_async,
                                             int env_override = 0,
                                             size_t n_ranks = 2u) noexcept {
    if (M == 0u) return 0u;
    if (env_override >= 16) {
        return std::min<uint32_t>(M, static_cast<uint32_t>(env_override));
    }
    if (inter_ubatch_async) {
        // Inter-ubatch async pipeline overlaps ubatch t on Stage 1 with ubatch t+1 on Stage 0.
        // Avoid splitting M <= 2048 so 256-expert MoE / HC weights are scanned only once per ubatch!
        if (is_moe || is_hc) {
            if (M <= 2048u) return M;
            return 1024u;
        }
        if (M <= 512u) return M;
        return 256u;
    }
    if (n_ranks >= 4u) {
        // N>=4 pipeline stages: keep K >= n_ranks micro-chunks when M allows so pipeline
        // bubble (N-1)/(K+N-1) stays bounded while still preserving MoE expert batching.
        if (is_moe || is_hc) {
            if (M >= 4096u) return 1024u;
            if (M >= 2048u) return 512u;
            if (M >= 1024u) return 256u;
            if (M >= 512u) return 128u;
            if (M >= 256u) return 64u;
            return std::max<uint32_t>(32u, M / 4u);
        }
        if (M >= 2048u) return 256u;
        if (M >= 512u) return 128u;
        if (M >= 256u) return 64u;
        return std::max<uint32_t>(16u, M / 4u);
    }
    if (is_moe || is_hc) {
        if (M >= 2048u) return 1024u;
        if (M >= 1024u) return 512u;
        if (M >= 512u) return 256u;
        if (M >= 256u) return 128u;
        return std::max<uint32_t>(32u, M / 2u);
    }
    if (M >= 2048u) return 256u;
    if (M >= 512u) return 128u;
    if (M >= 256u) return 64u;
    return std::max<uint32_t>(16u, M / 4u);
}

// Per-chunk QSA new-pool partition: assigns each newly completed/regrouped QSA pool to the
// earliest micro-chunk by which all of its member raw keys belonging to the current ubatch
// have been written. Preserves 100% bit-exact QSA pooled key cache semantics under micro-batching.
struct QsaPoolChunkSlice {
    uint32_t n_new_pools = 0;
    std::vector<int32_t> new_pool_idxs;
    std::vector<int64_t> new_pool_rep;
    std::vector<int32_t> new_pool_pos;
};

inline std::vector<QsaPoolChunkSlice> partition_qsa_new_pools_for_chunks(
    const std::vector<std::vector<uint32_t>>& chunk_tok_lists,
    const int64_t* idx_k_idxs,
    uint32_t M,
    uint32_t qsa_kpool,
    const int32_t* new_pool_idxs,
    const int64_t* new_pool_rep,
    const int32_t* new_pool_pos,
    uint32_t n_new_pools,
    bool has_pool_pos = true) {
    const size_t K = chunk_tok_lists.size();
    std::vector<QsaPoolChunkSlice> out(K);
    if (K == 0u || n_new_pools == 0u || qsa_kpool == 0u || !new_pool_idxs || !new_pool_rep) {
        return out;
    }
    if (K == 1u) {
        out[0].n_new_pools = n_new_pools;
        out[0].new_pool_idxs.assign(new_pool_idxs,
                                    new_pool_idxs + static_cast<size_t>(qsa_kpool) * n_new_pools);
        out[0].new_pool_rep.assign(new_pool_rep, new_pool_rep + n_new_pools);
        if (has_pool_pos && new_pool_pos) {
            out[0].new_pool_pos.assign(new_pool_pos, new_pool_pos + static_cast<size_t>(4u) * n_new_pools);
        }
        return out;
    }

    std::unordered_map<int64_t, size_t> cell_to_chunk;
    cell_to_chunk.reserve(static_cast<size_t>(M) * 2u);
    if (idx_k_idxs) {
        for (size_t k = 0; k < K; ++k) {
            for (uint32_t m : chunk_tok_lists[k]) {
                if (m < M) {
                    cell_to_chunk[idx_k_idxs[m]] = k;
                }
            }
        }
    }

    std::vector<std::vector<uint32_t>> chunk_orig_p(K);
    for (uint32_t p = 0; p < n_new_pools; ++p) {
        size_t target_k = 0u;
        const int32_t* prow = new_pool_idxs + static_cast<size_t>(p) * qsa_kpool;
        for (uint32_t j = 0; j < qsa_kpool; ++j) {
            auto it = cell_to_chunk.find(static_cast<int64_t>(prow[j]));
            if (it != cell_to_chunk.end() && it->second > target_k) {
                target_k = it->second;
            }
        }
        auto& dst = out[target_k];
        dst.n_new_pools++;
        dst.new_pool_idxs.insert(dst.new_pool_idxs.end(), prow, prow + qsa_kpool);
        dst.new_pool_rep.push_back(new_pool_rep[p]);
        chunk_orig_p[target_k].push_back(p);
    }
    if (has_pool_pos && new_pool_pos) {
        // GGML MRoPE/IMRoPE new_pool_pos is SoA [4, n_new_pools]: axis ax at [ax * n_new_pools + p].
        for (size_t k = 0; k < K; ++k) {
            auto& dst = out[k];
            const auto& orig = chunk_orig_p[k];
            if (orig.empty()) continue;
            dst.new_pool_pos.resize(static_cast<size_t>(4u) * orig.size());
            for (uint32_t ax = 0; ax < 4u; ++ax) {
                const int32_t* src_ax = new_pool_pos + static_cast<size_t>(ax) * n_new_pools;
                int32_t* dst_ax = dst.new_pool_pos.data() + static_cast<size_t>(ax) * orig.size();
                for (size_t i = 0; i < orig.size(); ++i) {
                    dst_ax[i] = src_ax[orig[i]];
                }
            }
        }
    }
    return out;
}

// Pure double-buffered ping-pong slot assignment and theoretical bubble ratio helper.
struct PpPingPongSchedule {
    size_t n_chunks = 0;
    size_t n_ranks = 0;
    size_t n_steps = 0;
    double bubble_fraction = 0.0;
    double theoretical_speedup = 1.0;
    std::vector<uint32_t> chunk_slots; // Ping-pong buffer slot (0/1) per chunk
};

inline PpPingPongSchedule build_pp_pingpong_schedule(size_t K, size_t n_ranks) {
    PpPingPongSchedule s;
    s.n_chunks = K;
    s.n_ranks = n_ranks;
    if (K == 0u || n_ranks == 0u) return s;
    s.n_steps = K + n_ranks - 1u;
    s.bubble_fraction = static_cast<double>(n_ranks - 1u) / static_cast<double>(s.n_steps);
    s.theoretical_speedup =
        (static_cast<double>(n_ranks) * static_cast<double>(K)) / static_cast<double>(s.n_steps);
    s.chunk_slots.resize(K);
    for (size_t k = 0; k < K; ++k) {
        s.chunk_slots[k] = static_cast<uint32_t>(k & 1u);
    }
    return s;
}

} // namespace cv84x6::backend
