#pragma once

#include "execute.hpp"
#include "pp_policy.hpp"
#include "backend/buffer.hpp"
#include "backend/context.hpp"
#include "backend/hc/request.hpp"
#include "cv84x6/isa.hpp"
#include "static_program.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

struct PpChunkSpec {
    std::vector<uint32_t> tok_list;
    bool contiguous = false;
    uint32_t c0 = 0;
    bool equal_multistream = false;
    uint32_t streams = 1;
    uint32_t tps = 0;
    uint32_t t0 = 0;
    bool is_first = false;
    bool is_last = false;
    uint32_t fixed_kv_bucket = 0;
};

// Cached unidirectional C2C CDMA transfer programs keyed by n_bytes (for optional CV84X6_PP_C2C=1).
struct PpC2cTransferEntry {
    detail::StaticProgram prog[2];
};

// Persistent 2-stage async ping-pong + inter-ubatch pipeline owned by BackendContext::pp_async_state.
// Thread safety contract:
//   - Main thread (Rank 0) owns sc0, stage_out_ions[0..1], and submits Stage 1 work packets.
//   - Transfer thread owns DeviceLink::copy_d2d from sc0.stage_out[slot] -> sc1.stage_in[slot].
//   - Stage 1 thread owns sc1 exclusively while any task is in flight.
//   - drain() waits for all in-flight tasks across both threads and rethrows any captured error.
class PpAsyncPipeline {
public:
    PpAsyncPipeline(BackendContext& parent, MultiDeviceGroup& group);
    ~PpAsyncPipeline();

    PpAsyncPipeline(const PpAsyncPipeline&) = delete;
    PpAsyncPipeline& operator=(const PpAsyncPipeline&) = delete;

    // Ensure double-buffered staging ION on Rank 0 (stage_out) and Rank 1 (stage_in) >= bytes.
    // Drains only if reallocation is actually needed (steady state: zero overhead!).
    void ensure_handoff_capacity(size_t bytes);

    // Acquire next ping-pong slot (0/1) for Stage 0 output copy (waits only if xfer still holds slot).
    uint32_t acquire_out_slot();

    // Submit a completed Stage 0 output in sc0's stage_out[slot] for async transfer + Stage 1 exec.
    void submit_handoff(uint32_t slot, size_t bytes, std::function<void()> stage1_fn);

    // Wait for all queued transfers and Stage 1 jobs to complete. Rethrows first captured exception.
    void drain();

    bool has_inflight() const noexcept {
        return inflight_tasks_.load(std::memory_order_acquire) > 0u;
    }

    // Register / consume deferred logits materialization for the most recently submitted async ubatch.
    using AsyncLogitsFn = std::function<void(void* dst, size_t offset, size_t size)>;
    void set_pending_async_logits(const ggml_tensor* tensor, AsyncLogitsFn fn);
    void clear_pending_async_logits();
    bool try_enqueue_get_tensor_async(const ggml_tensor* tensor, void* data, size_t offset, size_t size);
    bool try_materialize_sync_logits(const ggml_tensor* tensor, void* data, size_t offset, size_t size);

    // Optional hardware C2C unidirectional handoff (CV84X6_PP_C2C=1, 2-chip 4-core C2C topology only).
    bool try_c2c_handoff(IonBuffer& dst, size_t dst_off,
                         const IonBuffer& src, size_t src_off,
                         size_t bytes);

    // Timing stats for CV84X6_PP_PROFILE=1
    std::atomic<uint64_t> xfer_us_total{0};
    std::atomic<uint64_t> xfer_count{0};
    std::atomic<uint64_t> stage1_us_total{0};
    std::atomic<uint64_t> stage1_count{0};

private:
    struct XferItem {
        uint32_t slot = 0;
        size_t bytes = 0;
        std::function<void()> stage1_fn;
    };
    struct Stage1Item {
        uint32_t slot = 0;
        std::function<void()> stage1_fn;
    };

    void start_workers_locked();
    void xfer_loop();
    void stage1_loop();

    BackendContext& parent_;
    MultiDeviceGroup& group_;

    std::mutex mu_;
    std::condition_variable cv_out_free_;
    std::condition_variable cv_in_free_;
    std::condition_variable cv_xfer_;
    std::condition_variable cv_stage1_;
    std::condition_variable cv_drain_;

    bool started_ = false;
    bool stop_ = false;
    bool slot_out_busy_[2] = {false, false};
    bool slot_in_busy_[2] = {false, false};
    uint32_t next_slot_ = 0;
    size_t allocated_cap_ = 0;
    std::atomic<size_t> inflight_tasks_{0};

    static constexpr uint32_t kTailSlot = UINT32_MAX;

    std::deque<XferItem> xfer_q_;
    std::deque<Stage1Item> stage1_q_;
    std::exception_ptr err_;

    const ggml_tensor* pending_logits_tensor_ = nullptr;
    AsyncLogitsFn pending_logits_fn_;

    std::thread xfer_thr_;
    std::thread stage1_thr_;

    std::mutex c2c_mu_;
    std::unordered_map<uint64_t, PpC2cTransferEntry> c2c_cache_;
};

// Obtain (or lazily create & register drain hook for) the parent BackendContext's PpAsyncPipeline.
PpAsyncPipeline& ensure_pp_async_pipeline(BackendContext& ctx, MultiDeviceGroup& group);

// Native HC + QSA + PLE PP=2 execution (Decode M<=8 + Micro-batched & Inter-ubatch Async Prefill M>8).
ggml_status execute_multi_pp_hc(BackendContext& ctx,
                                MultiDeviceGroup& group,
                                const MatchedLlmGraph& g,
                                const std::vector<MatchedLlmGraph>& stage_g);

#endif

} // namespace cv84x6::backend
