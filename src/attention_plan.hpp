#pragma once

#include "cv84x6/jit_ops.hpp"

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

} // namespace cv84x6::detail
