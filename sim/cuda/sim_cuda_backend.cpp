#include "sim_cuda_backend.hpp"

#if defined(CV84X6_SIM_HAS_PTX)
#include "sim_kernels_ptx.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <memory>

namespace cv84x6::sim {

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = uint64_t;
constexpr CUresult kCudaSuccess = 0;

struct CudaDriverApi {
    std::shared_ptr<void> dl;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy)(CUcontext) = nullptr;
    CUresult (*cuCtxPushCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxPopCurrent)(CUcontext*) = nullptr;
    CUresult (*cuMemGetInfo)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;

    template <typename Fn>
    bool load_sym(Fn& out, const char* primary, const char* fallback = nullptr) {
        void* p = ::dlsym(dl.get(), primary);
        if (!p && fallback) p = ::dlsym(dl.get(), fallback);
        if (!p) return false;
        std::memcpy(&out, &p, sizeof(out));
        return true;
    }

    bool load(std::string* err) {
        void* h = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (h) dl.reset(h, [](void* handle) { ::dlclose(handle); });
        if (!dl) {
            if (err) *err = "libcuda.so.1 not available";
            return false;
        }
        bool ok = true;
        ok = ok && load_sym(cuInit, "cuInit");
        ok = ok && load_sym(cuDeviceGetCount, "cuDeviceGetCount");
        ok = ok && load_sym(cuDeviceGet, "cuDeviceGet");
        ok = ok && load_sym(cuDeviceGetName, "cuDeviceGetName");
        ok = ok && load_sym(cuCtxCreate, "cuCtxCreate_v2", "cuCtxCreate");
        ok = ok && load_sym(cuCtxDestroy, "cuCtxDestroy_v2", "cuCtxDestroy");
        ok = ok && load_sym(cuCtxPushCurrent, "cuCtxPushCurrent_v2", "cuCtxPushCurrent");
        ok = ok && load_sym(cuCtxPopCurrent, "cuCtxPopCurrent_v2", "cuCtxPopCurrent");
        // The old unversioned memory functions use 32-bit sizes/device pointers.
        ok = ok && load_sym(cuMemGetInfo, "cuMemGetInfo_v2");
        ok = ok && load_sym(cuMemAlloc, "cuMemAlloc_v2");
        ok = ok && load_sym(cuMemFree, "cuMemFree_v2");
        ok = ok && load_sym(cuMemHostAlloc, "cuMemHostAlloc");
        ok = ok && load_sym(cuMemFreeHost, "cuMemFreeHost");
        ok = ok && load_sym(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
        ok = ok && load_sym(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
        ok = ok && load_sym(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
        ok = ok && load_sym(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
        ok = ok && load_sym(cuStreamCreate, "cuStreamCreate");
        ok = ok && load_sym(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
        ok = ok && load_sym(cuStreamSynchronize, "cuStreamSynchronize");
        ok = ok && load_sym(cuModuleLoadData, "cuModuleLoadData");
        ok = ok && load_sym(cuModuleUnload, "cuModuleUnload");
        ok = ok && load_sym(cuModuleGetFunction, "cuModuleGetFunction");
        ok = ok && load_sym(cuLaunchKernel, "cuLaunchKernel");
        if (!ok) {
            if (err) *err = "Required CUDA Driver API symbols missing in libcuda.so.1";
            dl.reset();
            return false;
        }
        return true;
    }

};

// cuInit is process-wide. Repeating a failed cuInit on every simulated device
// can leak driver allocations. Keep a library lease on every live context so
// cleanup is safe even when static objects are destroyed in a different order.
struct ProcessDriver {
    CudaDriverApi api;
    std::string error;
    ProcessDriver() {
        if (!api.load(&error)) return;
        const auto rc = api.cuInit(0);
        if (rc != kCudaSuccess) error = "cuInit failed (" + std::to_string(rc) + ")";
    }
};

struct ScratchBuf {
    CUdeviceptr dev = 0;
    size_t cap = 0;
};

struct PinnedBuf {
    void* ptr = nullptr;
    size_t cap = 0;
};

uint32_t prec_elem_bytes(TiuPrec p) noexcept {
    switch (p) {
        case TiuPrec::Fp32:
        case TiuPrec::Int32: return 4u;
        case TiuPrec::Bf16:
        case TiuPrec::Int16: return 2u;
        case TiuPrec::Int8:  return 1u;
        default:             return 0u;
    }
}

bool invalid(std::string* err, const char* reason) {
    if (err) *err = reason;
    return false;
}

bool is_float(TiuPrec p) { return p == TiuPrec::Fp32 || p == TiuPrec::Bf16; }

uint32_t div_up(uint32_t n, uint32_t d) { return n / d + (n % d != 0); }

// Flattened kernels have one 32-bit linear thread index. Reject oversized
// launches before any multiplication, allocation, copy or device access.
bool elements_fit(std::initializer_list<uint32_t> dims, size_t limit = UINT32_MAX) {
    for (uint32_t d : dims) {
        if (!d || d > limit) return false;
        limit /= d;
    }
    return true;
}

bool valid_mm(uint32_t m, uint32_t n, uint32_t k) {
    // Two-dimensional 16x16 blocks, 64-bit element offsets, up to four bytes
    // per element. Account for B+C when calculating the tile budget.
    return m <= 65535u * 16u && elements_fit({m, n}, SIZE_MAX / 8) &&
           elements_fit({m, k}, SIZE_MAX / 8) && elements_fit({n, k}, SIZE_MAX / 8);
}

bool valid_width(uint32_t bytes) { return bytes == 1 || bytes == 2 || bytes == 4; }

struct Axis {
    uint32_t count, stride;
};

bool fits_layout(size_t capacity, std::array<Axis, 4> axes, bool writing) {
    // Count in elements. Sorting also accepts transposed destination strides.
    if (!capacity) return false;
    if (writing) {
        std::sort(axes.begin(), axes.end(), [](Axis a, Axis b) { return a.stride < b.stride; });
    }
    size_t span = 1;
    for (auto [n, stride] : axes) {
        if (!n) return false;
        if (n == 1) continue;
        if (writing && stride < span) return false; // two threads could write the same element
        if (stride > (capacity - span) / (n - 1u)) return false;
        span += static_cast<size_t>(n - 1u) * stride;
    }
    return true;
}

uint32_t prec_code(TiuPrec p) noexcept {
    return static_cast<uint32_t>(p);
}

} // namespace

struct SimCudaBackend::Impl {
    CudaDriverApi api;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    CUstream stream0 = nullptr;

    CUfunction fn_mm2 = nullptr;
    CUfunction fn_dq2 = nullptr;
    CUfunction fn_dq2_mm2_fused = nullptr;
    CUfunction fn_conv = nullptr;
    CUfunction fn_ar = nullptr;
    CUfunction fn_lin = nullptr;
    CUfunction fn_sfu = nullptr;
    CUfunction fn_cmp = nullptr;
    CUfunction fn_bc = nullptr;
    CUfunction fn_gdma_tensor = nullptr;
    CUfunction fn_gdma_gather = nullptr;
    CUfunction fn_cdma_allreduce = nullptr;

    // Reusable persistent VRAM workspace slots (avoid per-op cuMemAlloc overhead)
    ScratchBuf d_buf[5] = {};
    // Per-slot pinned host staging buffers for PinnedHostTileStreaming mode (no cross-slot H2D race)
    PinnedBuf h_pin[5] = {};

    std::string gpu_name;
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;
    uint64_t kernels_launched = 0;
    double total_kernel_ms = 0.0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    std::string init_msg;

    struct CtxGuard {
        Impl& owner;
        std::string* err;
        bool active;

        CtxGuard(Impl& o, std::string* e) : owner(o), err(e),
            active(o.ctx && o.api.cuCtxPushCurrent(o.ctx) == kCudaSuccess) {
            if (!active && err) *err = "cuCtxPushCurrent failed";
        }
        bool finish() {
            CUcontext popped = nullptr;
            active = false;
            if (owner.api.cuCtxPopCurrent(&popped) == kCudaSuccess && popped == owner.ctx) return true;
            if (err) *err = "cuCtxPopCurrent failed";
            return false;
        }
        ~CtxGuard() {
            if (!active) return;
            // An early return can leave asynchronous H2D reads in flight.
            // Drain them before another call reuses the pinned staging slots.
            owner.api.cuStreamSynchronize(owner.stream0);
            CUcontext popped = nullptr;
            owner.api.cuCtxPopCurrent(&popped);
        }
    };

    bool ensure_dev(int slot, size_t bytes, std::string* err) {
        if (bytes == 0) bytes = 256u;
        if (d_buf[slot].cap >= bytes && d_buf[slot].dev != 0) return true;
        if (api.cuStreamSynchronize(stream0) != kCudaSuccess) return false;
        if (d_buf[slot].dev != 0) {
            if (api.cuMemFree(d_buf[slot].dev) != kCudaSuccess) return false;
            d_buf[slot].dev = 0;
            d_buf[slot].cap = 0;
        }
        const size_t alloc_sz = std::max<size_t>(bytes, 4096u);
        if (api.cuMemAlloc(&d_buf[slot].dev, alloc_sz) != kCudaSuccess) {
            if (err) *err = "cuMemAlloc(" + std::to_string(alloc_sz) + "B) failed";
            return false;
        }
        d_buf[slot].cap = alloc_sz;
        return true;
    }

    bool ensure_pinned(int slot, size_t bytes) {
        if (bytes == 0) bytes = 256u;
        if (h_pin[slot].cap >= bytes && h_pin[slot].ptr != nullptr) return true;
        if (api.cuStreamSynchronize(stream0) != kCudaSuccess) return false;
        if (h_pin[slot].ptr != nullptr) {
            if (api.cuMemFreeHost(h_pin[slot].ptr) != kCudaSuccess) return false;
            h_pin[slot].ptr = nullptr;
            h_pin[slot].cap = 0;
        }
        const size_t alloc_sz = std::max<size_t>(bytes, 4096u);
        if (api.cuMemHostAlloc(&h_pin[slot].ptr, alloc_sz, 0u) != kCudaSuccess) {
            return false;
        }
        h_pin[slot].cap = alloc_sz;
        return true;
    }

    bool upload(int slot, const void* src, size_t bytes, bool pinned, std::string* err) {
        auto dst = d_buf[slot].dev;
        if (!src || !dst || bytes > d_buf[slot].cap || (pinned && !ensure_pinned(slot, bytes))) {
            if (err) *err = "Invalid CUDA upload buffer or pinned allocation failed";
            return false;
        }
        if (pinned) std::memcpy(h_pin[slot].ptr, src, bytes);
        const auto rc = pinned ? api.cuMemcpyHtoDAsync(dst, h_pin[slot].ptr, bytes, stream0)
                               : api.cuMemcpyHtoD(dst, src, bytes);
        if (rc != kCudaSuccess) {
            if (err) *err = "CUDA H2D failed (" + std::to_string(rc) + ")";
            return false;
        }
        h2d_bytes += bytes;
        return true;
    }

    bool download(int slot, void* dst, size_t bytes, bool pinned, std::string* err) {
        auto src = d_buf[slot].dev;
        if (!dst || !src || bytes > d_buf[slot].cap || (pinned && !ensure_pinned(slot, bytes))) {
            if (err) *err = "Invalid CUDA download buffer or pinned allocation failed";
            return false;
        }
        // An async read on the same stream already waits for the kernel.
        // Only expose its results after the stream completes successfully.
        auto rc = pinned ? api.cuMemcpyDtoHAsync(h_pin[slot].ptr, src, bytes, stream0)
                         : api.cuStreamSynchronize(stream0);
        if (rc == kCudaSuccess) {
            rc = pinned ? api.cuStreamSynchronize(stream0) : api.cuMemcpyDtoH(dst, src, bytes);
        }
        if (rc != kCudaSuccess) {
            if (err) *err = "CUDA stream or D2H failed (" + std::to_string(rc) + ")";
            return false;
        }
        if (pinned) std::memcpy(dst, h_pin[slot].ptr, bytes);
        d2h_bytes += bytes;
        return true;
    }

    void cleanup() noexcept {
        if (ctx && api.cuCtxPushCurrent(ctx) == kCudaSuccess) {
            if (stream0) api.cuStreamSynchronize(stream0);
            for (int i = 0; i < 5; ++i) {
                if (d_buf[i].dev) {
                    api.cuMemFree(d_buf[i].dev);
                    d_buf[i].dev = 0;
                    d_buf[i].cap = 0;
                }
            }
            for (int i = 0; i < 5; ++i) {
                if (h_pin[i].ptr) {
                    api.cuMemFreeHost(h_pin[i].ptr);
                    h_pin[i].ptr = nullptr;
                    h_pin[i].cap = 0;
                }
            }
            if (stream0) { api.cuStreamDestroy(stream0); stream0 = nullptr; }
            if (mod) { api.cuModuleUnload(mod); mod = nullptr; }
            CUcontext popped = nullptr;
            api.cuCtxPopCurrent(&popped);
        }
        if (ctx) {
            api.cuCtxDestroy(ctx);
            ctx = nullptr;
        }
        api.dl.reset();
    }
};

SimCudaBackend::~SimCudaBackend() {
    shutdown();
}

void SimCudaBackend::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    shutdown_locked();
}

void SimCudaBackend::shutdown_locked() noexcept {
    active_ = false;
    active_mem_mode_ = SimCudaMemMode::Streaming;
    if (impl_) {
        impl_->cleanup();
        delete impl_;
        impl_ = nullptr;
    }
}

bool SimCudaBackend::init(SimCudaMode mode, SimCudaMemMode mem_mode,
                          uint64_t virtual_ion_footprint_bytes, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    shutdown_locked();
    if (err) err->clear();
    impl_ = new Impl();

    if (mode == SimCudaMode::ForceOff) {
        impl_->init_msg = "CUDA disabled by CV84X6_SIM_CUDA=0";
        active_ = false;
        return true;
    }

#if !defined(CV84X6_SIM_HAS_PTX)
    (void)mem_mode;
    (void)virtual_ion_footprint_bytes;
    impl_->init_msg = "Simulator built without embedded CUDA PTX";
    if (mode == SimCudaMode::ForceOn) {
        if (err) *err = impl_->init_msg;
        return false;
    }
    return true;
#else
    auto unavailable = [&](const std::string& why) {
        impl_->init_msg = why;
        impl_->cleanup();
        if (mode == SimCudaMode::ForceOn && err) *err = why;
        return mode != SimCudaMode::ForceOn;
    };
    static const ProcessDriver driver;
    if (!driver.error.empty()) return unavailable(driver.error);
    impl_->api = driver.api;
    int count = 0;
    if (impl_->api.cuDeviceGetCount(&count) != kCudaSuccess || count <= 0) return unavailable("No CUDA GPU detected");
    if (impl_->api.cuDeviceGet(&impl_->dev, 0) != kCudaSuccess) return unavailable("cuDeviceGet(0) failed");
    char name_buf[128] = {};
    if (impl_->api.cuDeviceGetName(name_buf, sizeof(name_buf), impl_->dev) == kCudaSuccess) {
        impl_->gpu_name = name_buf;
    } else {
        impl_->gpu_name = "CUDA GPU";
    }
    if (impl_->api.cuCtxCreate(&impl_->ctx, 0u, impl_->dev) != kCudaSuccess || !impl_->ctx) {
        return unavailable("cuCtxCreate failed");
    }

    size_t free_b = 0, total_b = 0;
    if (impl_->api.cuMemGetInfo(&free_b, &total_b) == kCudaSuccess) {
        impl_->vram_free = static_cast<uint64_t>(free_b);
        impl_->vram_total = static_cast<uint64_t>(total_b);
    }

    if (impl_->api.cuModuleLoadData(&impl_->mod, kSimCudaPtxBytes) != kCudaSuccess || !impl_->mod) {
        return unavailable("cuModuleLoadData(kSimCudaPtxBytes) failed");
    }

    auto load_fn = [&](CUfunction& fn, const char* sym) -> bool {
        return impl_->api.cuModuleGetFunction(&fn, impl_->mod, sym) == kCudaSuccess && fn != nullptr;
    };
    const bool fns_ok =
        load_fn(impl_->fn_mm2, "sim_mm2_kernel") &&
        load_fn(impl_->fn_dq2, "sim_dq2_kernel") &&
        load_fn(impl_->fn_dq2_mm2_fused, "sim_dq2_mm2_fused_kernel") &&
        load_fn(impl_->fn_conv, "sim_conv_kernel") &&
        load_fn(impl_->fn_ar, "sim_ar_kernel") &&
        load_fn(impl_->fn_lin, "sim_lin_kernel") &&
        load_fn(impl_->fn_sfu, "sim_sfu_kernel") &&
        load_fn(impl_->fn_cmp, "sim_cmp_kernel") &&
        load_fn(impl_->fn_bc, "sim_bc_kernel") &&
        load_fn(impl_->fn_gdma_tensor, "sim_gdma_tensor_kernel") &&
        load_fn(impl_->fn_gdma_gather, "sim_gdma_gather_kernel") &&
        load_fn(impl_->fn_cdma_allreduce, "sim_cdma_allreduce_kernel");
    if (!fns_ok) {
        return unavailable("Failed to resolve one or more CUDA kernels from embedded PTX");
    }

    if (impl_->api.cuStreamCreate(&impl_->stream0, 0u) != kCudaSuccess || !impl_->stream0) {
        return unavailable("cuStreamCreate failed");
    }

    // Pop context from init thread so any worker thread can cleanly push/pop it on demand.
    CUcontext popped = nullptr;
    if (impl_->api.cuCtxPopCurrent(&popped) != kCudaSuccess || popped != impl_->ctx) {
        return unavailable("cuCtxPopCurrent failed at initialization");
    }

    // Select dual GPU memory mode: VRAM resident vs Pinned Host + Tile Streaming.
    constexpr uint64_t kVramReserveBytes = 192ULL * 1024ULL * 1024ULL;
    if (mem_mode == SimCudaMemMode::Resident) {
        active_mem_mode_ = SimCudaMemMode::Resident;
    } else if (mem_mode == SimCudaMemMode::Streaming) {
        active_mem_mode_ = SimCudaMemMode::Streaming;
    } else {
        const uint64_t usable_vram = (impl_->vram_free > kVramReserveBytes)
                                         ? (impl_->vram_free - kVramReserveBytes)
                                         : 0ULL;
        if (virtual_ion_footprint_bytes > 0 && virtual_ion_footprint_bytes <= usable_vram) {
            active_mem_mode_ = SimCudaMemMode::Resident;
        } else {
            active_mem_mode_ = SimCudaMemMode::Streaming;
        }
    }

    active_ = true;
    impl_->init_msg = "CUDA active on " + impl_->gpu_name;
    return true;
#endif
}

CudaBackendStats SimCudaBackend::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    CudaBackendStats st;
    st.active = active_;
    st.available = active_;
    st.active_mem_mode = active_mem_mode_;
    if (impl_) {
        st.gpu_name = impl_->gpu_name;
        st.vram_total_bytes = impl_->vram_total;
        st.vram_free_bytes = impl_->vram_free;
        st.kernels_launched = impl_->kernels_launched;
        st.total_kernel_ms = impl_->total_kernel_ms;
        st.h2d_bytes = impl_->h2d_bytes;
        st.d2h_bytes = impl_->d2h_bytes;
        st.init_message = impl_->init_msg;
    }
    return st;
}

bool SimCudaBackend::run_mm2(const void* a, const void* b, const void* bias, void* c,
                             uint32_t M, uint32_t N, uint32_t K, uint32_t mode,
                             TiuPrec a_prec, TiuPrec b_prec, TiuPrec r_prec, TiuPrec bias_prec,
                             bool a_signed, bool b_signed, bool has_bias, bool res_add, bool do_relu,
                             std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!a || !b || !c || (has_bias && !bias) || mode > 2 || !valid_mm(M, N, K) ||
        !prec_elem_bytes(a_prec) || !prec_elem_bytes(b_prec) || !prec_elem_bytes(r_prec) ||
        (has_bias && !prec_elem_bytes(bias_prec))) return invalid(err, "Invalid MM2 operands, grid or precision");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t a_eb = prec_elem_bytes(a_prec);
    const uint32_t b_eb = prec_elem_bytes(b_prec);
    const uint32_t r_eb = prec_elem_bytes(r_prec);
    const uint32_t bias_eb = prec_elem_bytes(bias_prec);

    const size_t a_bytes = static_cast<size_t>(M) * K * a_eb;
    const size_t b_bytes = static_cast<size_t>(N) * K * b_eb;
    const size_t c_bytes = static_cast<size_t>(M) * N * r_eb;
    const size_t bias_bytes = has_bias ? (static_cast<size_t>(N) * bias_eb) : 0u;
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);

    // Tile along N when B + C exceeds a streaming tile budget (lets 2 GiB GPUs run huge matrices!)
    constexpr size_t kStreamTileBudget = 64ULL * 1024ULL * 1024ULL;
    const bool tile_n = (mode == 0u) && pinned && (b_bytes + c_bytes > kStreamTileBudget) && N > 256u;

    if (!tile_n) {
        if (!impl_->ensure_dev(0, a_bytes, err) ||
            !impl_->ensure_dev(1, b_bytes, err) ||
            !impl_->ensure_dev(2, c_bytes, err) ||
            (has_bias && !impl_->ensure_dev(3, bias_bytes, err))) {
            return false;
        }
        if (!impl_->upload(0, a, a_bytes, pinned, err) ||
            !impl_->upload(1, b, b_bytes, pinned, err)) return false;
        if (has_bias && bias) {
            if (!impl_->upload(3, bias, bias_bytes, pinned, err)) return false;
        }
        if (res_add) {
            if (!impl_->upload(2, c, c_bytes, pinned, err)) return false;
        }

        CUdeviceptr dA = impl_->d_buf[0].dev;
        CUdeviceptr dB = impl_->d_buf[1].dev;
        CUdeviceptr dBias = has_bias ? impl_->d_buf[3].dev : 0ULL;
        CUdeviceptr dC = impl_->d_buf[2].dev;
        uint32_t ap = prec_code(a_prec), bp = prec_code(b_prec), rp = prec_code(r_prec), bip = prec_code(bias_prec);
        uint32_t as = a_signed ? 1u : 0u, bs = b_signed ? 1u : 0u;
        uint32_t hb = has_bias ? 1u : 0u, ra = res_add ? 1u : 0u, rl = do_relu ? 1u : 0u;

        void* params[] = {
            &dA, &dB, &dBias, &dC,
            &M, &N, &K, &mode,
            &ap, &bp, &rp, &bip,
            &as, &bs, &hb, &ra, &rl
        };
        const uint32_t gx = div_up(N, 16u);
        const uint32_t gy = div_up(M, 16u);
        if (impl_->api.cuLaunchKernel(impl_->fn_mm2, gx, gy, 1u, 16u, 16u, 1u,
                                      0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
            if (err) *err = "cuLaunchKernel(sim_mm2_kernel) failed";
            return false;
        }
        if (!impl_->download(2, c, c_bytes, pinned, err)) return false;
        impl_->kernels_launched++;
    } else {
        // Pinned-Host + Tile Streaming along N dimension for mode == NT
        const size_t row_cost = static_cast<size_t>(K) * b_eb + static_cast<size_t>(M) * r_eb;
        const auto budget = static_cast<uint32_t>(kStreamTileBudget / row_cost);
        const uint32_t n_tile = std::min(N, std::max(1u, budget & ~15u));
        if (!impl_->ensure_dev(0, a_bytes, err) ||
            !impl_->ensure_dev(1, static_cast<size_t>(n_tile) * K * b_eb, err) ||
            !impl_->ensure_dev(2, static_cast<size_t>(M) * n_tile * r_eb, err) ||
            (has_bias && !impl_->ensure_dev(3, static_cast<size_t>(n_tile) * bias_eb, err))) {
            return false;
        }
        if (!impl_->upload(0, a, a_bytes, true, err)) return false;

        std::vector<uint8_t> c_tile_host(static_cast<size_t>(M) * n_tile * r_eb);
        for (uint32_t n0 = 0; n0 < N; ) {
            const uint32_t cur_n = std::min(n_tile, N - n0);
            const auto* b_src = static_cast<const uint8_t*>(b) + static_cast<size_t>(n0) * K * b_eb;
            if (!impl_->upload(1, b_src, static_cast<size_t>(cur_n) * K * b_eb, true, err)) return false;
            if (has_bias && bias) {
                const auto* bi_src = static_cast<const uint8_t*>(bias) + static_cast<size_t>(n0) * bias_eb;
                if (!impl_->upload(3, bi_src, static_cast<size_t>(cur_n) * bias_eb, true, err)) return false;
            }
            if (res_add) {
                for (uint32_t m = 0; m < M; ++m) {
                    std::memcpy(c_tile_host.data() + static_cast<size_t>(m) * cur_n * r_eb,
                                static_cast<const uint8_t*>(c) + (static_cast<size_t>(m) * N + n0) * r_eb,
                                static_cast<size_t>(cur_n) * r_eb);
                }
                if (!impl_->upload(2, c_tile_host.data(), static_cast<size_t>(M) * cur_n * r_eb, true, err)) return false;
            }

            CUdeviceptr dA = impl_->d_buf[0].dev;
            CUdeviceptr dB = impl_->d_buf[1].dev;
            CUdeviceptr dBias = has_bias ? impl_->d_buf[3].dev : 0ULL;
            CUdeviceptr dC = impl_->d_buf[2].dev;
            uint32_t cn = cur_n;
            uint32_t ap = prec_code(a_prec), bp = prec_code(b_prec), rp = prec_code(r_prec), bip = prec_code(bias_prec);
            uint32_t as = a_signed ? 1u : 0u, bs = b_signed ? 1u : 0u;
            uint32_t hb = has_bias ? 1u : 0u, ra = res_add ? 1u : 0u, rl = do_relu ? 1u : 0u;
            void* params[] = {
                &dA, &dB, &dBias, &dC,
                &M, &cn, &K, &mode,
                &ap, &bp, &rp, &bip,
                &as, &bs, &hb, &ra, &rl
            };
            const uint32_t gx = div_up(cur_n, 16u);
            const uint32_t gy = div_up(M, 16u);
            if (impl_->api.cuLaunchKernel(impl_->fn_mm2, gx, gy, 1u, 16u, 16u, 1u,
                                          0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
                if (err) *err = "cuLaunchKernel(sim_mm2_kernel tile) failed";
                return false;
            }
            if (!impl_->download(2, c_tile_host.data(), static_cast<size_t>(M) * cur_n * r_eb, true, err)) return false;
            for (uint32_t m = 0; m < M; ++m) {
                std::memcpy(static_cast<uint8_t*>(c) + (static_cast<size_t>(m) * N + n0) * r_eb,
                            c_tile_host.data() + static_cast<size_t>(m) * cur_n * r_eb,
                            static_cast<size_t>(cur_n) * r_eb);
            }
            n0 += cur_n;
            impl_->kernels_launched++;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_dq2(const uint8_t* q_in, const uint32_t* sz_in, void* out,
                             uint32_t rows, uint32_t W, uint32_t gsize,
                             uint32_t q_bits, bool q_signed, TiuPrec out_prec,
                             std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!q_in || !sz_in || !out || !gsize || (q_bits != 4 && q_bits != 8) ||
        !elements_fit({rows, W}) || !is_float(out_prec)) return invalid(err, "Invalid DQ2 operands or shape");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t ng = div_up(W, gsize);
    const size_t q_row_bytes = (q_bits == 4u) ? ((static_cast<size_t>(W) + 1u) >> 1) : static_cast<size_t>(W);
    const size_t q_bytes = static_cast<size_t>(rows) * q_row_bytes;
    const size_t sz_bytes = static_cast<size_t>(rows) * ng * sizeof(uint32_t);
    const size_t out_bytes = static_cast<size_t>(rows) * W * prec_elem_bytes(out_prec);
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);

    if (!impl_->ensure_dev(0, q_bytes, err) ||
        !impl_->ensure_dev(1, sz_bytes, err) ||
        !impl_->ensure_dev(2, out_bytes, err)) {
        return false;
    }
    if (!impl_->upload(0, q_in, q_bytes, pinned, err)) return false;
    if (!impl_->upload(1, sz_in, sz_bytes, pinned, err)) return false;

    CUdeviceptr dQ = impl_->d_buf[0].dev;
    CUdeviceptr dSz = impl_->d_buf[1].dev;
    CUdeviceptr dOut = impl_->d_buf[2].dev;
    uint32_t qs = q_signed ? 1u : 0u;
    uint32_t op = prec_code(out_prec);
    void* params[] = {&dQ, &dSz, &dOut, &rows, &W, &gsize, &q_bits, &qs, &op};
    const uint32_t total = rows * W;
    const uint32_t gx = div_up(total, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_dq2, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_dq2_kernel) failed";
        return false;
    }
    if (!impl_->download(2, out, out_bytes, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_dq2_mm2_fused(const void* a, const uint8_t* wq, const uint32_t* wsz,
                                       const void* bias, void* c,
                                       uint32_t M, uint32_t N, uint32_t K, uint32_t gsize,
                                       uint32_t q_bits, bool q_signed,
                                       TiuPrec a_prec, TiuPrec r_prec, bool has_bias, bool res_add,
                                       std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!a || !wq || !wsz || !c || (has_bias && !bias) || !valid_mm(M, N, K) ||
        !gsize || (q_bits != 4 && q_bits != 8) || !is_float(a_prec) || !is_float(r_prec))
        return invalid(err, "Invalid fused DQ2/MM2 operands or shape");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t a_eb = prec_elem_bytes(a_prec);
    const uint32_t r_eb = prec_elem_bytes(r_prec);
    const uint32_t ng = div_up(K, gsize);
    const size_t w_row_bytes = (q_bits == 4u) ? ((static_cast<size_t>(K) + 1u) >> 1) : static_cast<size_t>(K);
    const size_t a_bytes = static_cast<size_t>(M) * K * a_eb;
    const size_t wq_bytes = static_cast<size_t>(N) * w_row_bytes;
    const size_t wsz_bytes = static_cast<size_t>(N) * ng * sizeof(uint32_t);
    const size_t c_bytes = static_cast<size_t>(M) * N * r_eb;
    const size_t bias_bytes = has_bias ? (static_cast<size_t>(N) * sizeof(float)) : 0u;
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);

    if (!impl_->ensure_dev(0, a_bytes, err) ||
        !impl_->ensure_dev(1, wq_bytes, err) ||
        !impl_->ensure_dev(2, wsz_bytes, err) ||
        !impl_->ensure_dev(3, c_bytes, err) ||
        (has_bias && !impl_->ensure_dev(4, bias_bytes, err))) {
        return false;
    }
    if (!impl_->upload(0, a, a_bytes, pinned, err)) return false;
    if (!impl_->upload(1, wq, wq_bytes, pinned, err)) return false;
    if (!impl_->upload(2, wsz, wsz_bytes, pinned, err)) return false;
    if (has_bias && bias && !impl_->upload(4, bias, bias_bytes, pinned, err)) return false;
    if (res_add && !impl_->upload(3, c, c_bytes, pinned, err)) return false;

    CUdeviceptr dA = impl_->d_buf[0].dev;
    CUdeviceptr dWq = impl_->d_buf[1].dev;
    CUdeviceptr dWsz = impl_->d_buf[2].dev;
    CUdeviceptr dBias = has_bias ? impl_->d_buf[4].dev : 0ULL;
    CUdeviceptr dC = impl_->d_buf[3].dev;
    uint32_t qs = q_signed ? 1u : 0u;
    uint32_t ap = prec_code(a_prec), rp = prec_code(r_prec);
    uint32_t hb = has_bias ? 1u : 0u, ra = res_add ? 1u : 0u;

    void* params[] = {
        &dA, &dWq, &dWsz, &dBias, &dC,
        &M, &N, &K, &gsize, &q_bits, &qs,
        &ap, &rp, &hb, &ra
    };
    const uint32_t gx = div_up(N, 16u);
    const uint32_t gy = div_up(M, 16u);
    if (impl_->api.cuLaunchKernel(impl_->fn_dq2_mm2_fused, gx, gy, 1u, 16u, 16u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_dq2_mm2_fused_kernel) failed";
        return false;
    }
    if (!impl_->download(3, c, c_bytes, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_conv(const void* x, const void* w, const void* bias, void* y,
                              uint32_t N, uint32_t IC, uint32_t IH, uint32_t IW,
                              uint32_t OC, uint32_t OH, uint32_t OW,
                              uint32_t KH, uint32_t KW,
                              uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                              uint32_t dh, uint32_t dw, TiuPrec prec, bool has_bias, bool do_relu,
                              std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!x || !w || !y || (has_bias && !bias) || !sh || !sw || !dh || !dw || !prec_elem_bytes(prec) ||
        !elements_fit({N, OC, OH, OW}) || !elements_fit({N, IC, IH, IW}, SIZE_MAX / 4) ||
        !elements_fit({OC, IC, KH, KW}, SIZE_MAX / 4)) return invalid(err, "Invalid convolution operands or shape");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t eb = prec_elem_bytes(prec);
    const size_t x_b = static_cast<size_t>(N) * IC * IH * IW * eb;
    const size_t w_b = static_cast<size_t>(OC) * IC * KH * KW * eb;
    const size_t y_b = static_cast<size_t>(N) * OC * OH * OW * eb;
    const size_t b_b = has_bias ? (static_cast<size_t>(OC) * sizeof(float)) : 0u;
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);

    if (!impl_->ensure_dev(0, x_b, err) ||
        !impl_->ensure_dev(1, w_b, err) ||
        !impl_->ensure_dev(2, y_b, err) ||
        (has_bias && !impl_->ensure_dev(3, b_b, err))) {
        return false;
    }
    if (!impl_->upload(0, x, x_b, pinned, err)) return false;
    if (!impl_->upload(1, w, w_b, pinned, err)) return false;
    if (has_bias && bias && !impl_->upload(3, bias, b_b, pinned, err)) return false;

    CUdeviceptr dX = impl_->d_buf[0].dev;
    CUdeviceptr dW = impl_->d_buf[1].dev;
    CUdeviceptr dBias = has_bias ? impl_->d_buf[3].dev : 0ULL;
    CUdeviceptr dY = impl_->d_buf[2].dev;
    uint32_t pc = prec_code(prec), hb = has_bias ? 1u : 0u, rl = do_relu ? 1u : 0u;
    void* params[] = {
        &dX, &dW, &dBias, &dY,
        &N, &IC, &IH, &IW, &OC, &OH, &OW, &KH, &KW,
        &sh, &sw, &ph, &pw, &dh, &dw, &pc, &hb, &rl
    };
    const uint32_t total = N * OC * OH * OW;
    const uint32_t gx = div_up(total, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_conv, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_conv_kernel) failed";
        return false;
    }
    if (!impl_->download(2, y, y_b, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_ar(const void* a, const void* b, const void* c_in, void* y,
                            uint32_t n_elems, ArEuType op,
                            TiuPrec a_prec, TiuPrec b_prec, TiuPrec r_prec,
                            bool b_is_const, uint32_t b_const_raw,
                            bool c_is_const, uint32_t c_const_raw,
                            std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    switch (op) {
        case ArEuType::Abs: case ArEuType::Cast: case ArEuType::Copy: break;
        case ArEuType::Add: case ArEuType::Sub: case ArEuType::Mul: case ArEuType::Div:
        case ArEuType::Min: case ArEuType::Max: case ArEuType::Mac: case ArEuType::Clamp:
        case ArEuType::AddSatu: case ArEuType::SubSatu: case ArEuType::MulSatu:
        case ArEuType::FuseMulCast: case ArEuType::FsubAbs:
            if (!b_is_const && !b) return invalid(err, "Missing AR operand");
            break;
        default: return invalid(err, "Unsupported CUDA AR opcode");
    }
    if (!a || !y || !n_elems || !prec_elem_bytes(a_prec) || !prec_elem_bytes(b_prec) ||
        !prec_elem_bytes(r_prec) || (op == ArEuType::Clamp && !c_is_const && !c_in))
        return invalid(err, "Invalid AR operands or precision");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t a_b = static_cast<size_t>(n_elems) * prec_elem_bytes(a_prec);
    const size_t b_b = (!b_is_const && b) ? (static_cast<size_t>(n_elems) * prec_elem_bytes(b_prec)) : 0u;
    const size_t c_b = (!c_is_const && c_in) ? (static_cast<size_t>(n_elems) * prec_elem_bytes(a_prec)) : 0u;
    const size_t y_b = static_cast<size_t>(n_elems) * prec_elem_bytes(r_prec);
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);

    if (!impl_->ensure_dev(0, a_b, err) ||
        (b_b > 0 && !impl_->ensure_dev(1, b_b, err)) ||
        (c_b > 0 && !impl_->ensure_dev(2, c_b, err)) ||
        !impl_->ensure_dev(3, y_b, err)) {
        return false;
    }
    if (!impl_->upload(0, a, a_b, pinned, err)) return false;
    if (b_b > 0 && !impl_->upload(1, b, b_b, pinned, err)) return false;
    if (c_b > 0 && !impl_->upload(2, c_in, c_b, pinned, err)) return false;
    if (op == ArEuType::Mac && !impl_->upload(3, y, y_b, pinned, err)) return false;

    CUdeviceptr dA = impl_->d_buf[0].dev;
    CUdeviceptr dB = (b_b > 0) ? impl_->d_buf[1].dev : 0ULL;
    CUdeviceptr dC = (c_b > 0) ? impl_->d_buf[2].dev : 0ULL;
    CUdeviceptr dY = impl_->d_buf[3].dev;
    uint32_t op_u = static_cast<uint32_t>(op);
    uint32_t ap = prec_code(a_prec), bp = prec_code(b_prec), rp = prec_code(r_prec);
    uint32_t bc = b_is_const ? 1u : 0u, cc = c_is_const ? 1u : 0u;
    void* params[] = {&dA, &dB, &dC, &dY, &n_elems, &op_u, &ap, &bp, &rp, &bc, &b_const_raw, &cc, &c_const_raw};
    const uint32_t gx = div_up(n_elems, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_ar, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_ar_kernel) failed";
        return false;
    }
    if (!impl_->download(3, y, y_b, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_lin(const void* x, const void* a, const void* b, void* y,
                             uint32_t n_elems, uint32_t mode, TiuPrec prec,
                             bool a_is_const, float a_const, bool b_is_const, float b_const,
                             std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!x || !y || (!a_is_const && !a && mode == 0) || (!b_is_const && !b) ||
        mode > 1 || !n_elems || !prec_elem_bytes(prec)) return invalid(err, "Invalid LIN operands or mode");
    if (mode == 1) a_is_const = true;
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t n_b = static_cast<size_t>(n_elems) * prec_elem_bytes(prec);
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);
    if (!impl_->ensure_dev(0, n_b, err) ||
        (!a_is_const && !impl_->ensure_dev(1, n_b, err)) ||
        (!b_is_const && !impl_->ensure_dev(2, n_b, err)) ||
        !impl_->ensure_dev(3, n_b, err)) {
        return false;
    }
    if (!impl_->upload(0, x, n_b, pinned, err)) return false;
    if (!a_is_const && a && !impl_->upload(1, a, n_b, pinned, err)) return false;
    if (!b_is_const && b && !impl_->upload(2, b, n_b, pinned, err)) return false;

    CUdeviceptr dX = impl_->d_buf[0].dev;
    CUdeviceptr dA = !a_is_const ? impl_->d_buf[1].dev : 0ULL;
    CUdeviceptr dB = !b_is_const ? impl_->d_buf[2].dev : 0ULL;
    CUdeviceptr dY = impl_->d_buf[3].dev;
    uint32_t pc = prec_code(prec), ac = a_is_const ? 1u : 0u, bc = b_is_const ? 1u : 0u;
    void* params[] = {&dX, &dA, &dB, &dY, &n_elems, &mode, &pc, &ac, &a_const, &bc, &b_const};
    const uint32_t gx = div_up(n_elems, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_lin, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_lin_kernel) failed";
        return false;
    }
    if (!impl_->download(3, y, n_b, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_sfu(const void* x, void* y, uint32_t n_elems,
                             SfuEuType eu, TiuPrec in_prec, TiuPrec out_prec,
                             std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!x || !y || !n_elems || !is_float(in_prec) || !is_float(out_prec) ||
        (eu != SfuEuType::Rsqrt && eu != SfuEuType::Taylor && eu != SfuEuType::Taylor4x &&
         eu != SfuEuType::Normalize)) return invalid(err, "Invalid SFU operands or opcode");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t x_b = static_cast<size_t>(n_elems) * prec_elem_bytes(in_prec);
    const size_t y_b = static_cast<size_t>(n_elems) * prec_elem_bytes(out_prec);
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);
    if (!impl_->ensure_dev(0, x_b, err) || !impl_->ensure_dev(1, y_b, err)) return false;
    if (!impl_->upload(0, x, x_b, pinned, err)) return false;

    CUdeviceptr dX = impl_->d_buf[0].dev;
    CUdeviceptr dY = impl_->d_buf[1].dev;
    uint32_t eu_u = static_cast<uint32_t>(eu);
    uint32_t ip = prec_code(in_prec), op = prec_code(out_prec);
    void* params[] = {&dX, &dY, &n_elems, &eu_u, &ip, &op};
    const uint32_t gx = div_up(n_elems, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_sfu, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_sfu_kernel) failed";
        return false;
    }
    if (!impl_->download(1, y, y_b, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_cmp(const void* op0, const void* op1, const void* op2, const void* op3, void* out,
                             uint32_t n_elems, CmpEuType eu, TiuPrec cmp_prec, TiuPrec sel_prec,
                             bool op1_const, uint32_t op1_raw,
                             bool op2_const, uint32_t op2_raw,
                             bool op3_const, uint32_t op3_raw,
                             std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!op0 || !out || !n_elems || (!op1_const && !op1) || (!op2_const && !op2) ||
        (!op3_const && !op3) || eu < CmpEuType::GtAndSg || eu > CmpEuType::Sl ||
        !prec_elem_bytes(cmp_prec) || !prec_elem_bytes(sel_prec)) return invalid(err, "Invalid CMP operands or opcode");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t c_b = static_cast<size_t>(n_elems) * prec_elem_bytes(cmp_prec);
    const size_t s_b = static_cast<size_t>(n_elems) * prec_elem_bytes(sel_prec);
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);
    if (!impl_->ensure_dev(0, c_b, err) ||
        (!op1_const && !impl_->ensure_dev(1, c_b, err)) ||
        (!op2_const && !impl_->ensure_dev(2, s_b, err)) ||
        (!op3_const && !impl_->ensure_dev(3, s_b, err)) ||
        !impl_->ensure_dev(4, s_b, err)) {
        return false;
    }
    if (!impl_->upload(0, op0, c_b, pinned, err)) return false;
    if (!op1_const && op1 && !impl_->upload(1, op1, c_b, pinned, err)) return false;
    if (!op2_const && op2 && !impl_->upload(2, op2, s_b, pinned, err)) return false;
    if (!op3_const && op3 && !impl_->upload(3, op3, s_b, pinned, err)) return false;

    CUdeviceptr d0 = impl_->d_buf[0].dev;
    CUdeviceptr d1 = !op1_const ? impl_->d_buf[1].dev : 0ULL;
    CUdeviceptr d2 = !op2_const ? impl_->d_buf[2].dev : 0ULL;
    CUdeviceptr d3 = !op3_const ? impl_->d_buf[3].dev : 0ULL;
    CUdeviceptr dOut = impl_->d_buf[4].dev;
    uint32_t eu_u = static_cast<uint32_t>(eu);
    uint32_t cp = prec_code(cmp_prec), sp = prec_code(sel_prec);
    uint32_t c1 = op1_const ? 1u : 0u, c2 = op2_const ? 1u : 0u, c3 = op3_const ? 1u : 0u;
    void* params[] = {
        &d0, &d1, &d2, &d3, &dOut,
        &n_elems, &eu_u, &cp, &sp,
        &c1, &op1_raw, &c2, &op2_raw, &c3, &op3_raw
    };
    const uint32_t gx = div_up(n_elems, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_cmp, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_cmp_kernel) failed";
        return false;
    }
    if (!impl_->download(4, out, s_b, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_bc(const void* src, void* dst, uint32_t N, uint32_t C, uint32_t H, uint32_t W,
                            uint32_t mode, uint32_t elem_bytes, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!src || !dst || !valid_width(elem_bytes) || mode > 1 || !elements_fit({N, C, H, W}))
        return invalid(err, "Invalid broadcast operands or shape");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t dst_b = static_cast<size_t>(N) * C * H * W * elem_bytes;
    const size_t src_b = (mode == 1u) ? (static_cast<size_t>(N) * H * W * elem_bytes) : dst_b;
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);
    if (!impl_->ensure_dev(0, src_b, err) || !impl_->ensure_dev(1, dst_b, err)) return false;
    if (!impl_->upload(0, src, src_b, pinned, err)) return false;

    CUdeviceptr dS = impl_->d_buf[0].dev;
    CUdeviceptr dD = impl_->d_buf[1].dev;
    void* params[] = {&dS, &dD, &N, &C, &H, &W, &mode, &elem_bytes};
    const uint32_t total = N * C * H * W;
    const uint32_t gx = div_up(total, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_bc, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_bc_kernel) failed";
        return false;
    }
    if (!impl_->download(1, dst, dst_b, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_gdma_tensor(const void* src, size_t src_buf_bytes,
                                     void* dst, size_t dst_buf_bytes,
                                     uint32_t sn, uint32_t sc, uint32_t sh, uint32_t sw,
                                     uint32_t s_ns, uint32_t s_cs, uint32_t s_hs, uint32_t s_ws,
                                     uint32_t d_ns, uint32_t d_cs, uint32_t d_hs, uint32_t d_ws,
                                     uint32_t elem_bytes, bool fill_en, uint32_t fill_val,
                                     std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!dst || !valid_width(elem_bytes) || !elements_fit({sn, sc, sh, sw}) ||
        !fits_layout(dst_buf_bytes / elem_bytes, {{{sn,d_ns}, {sc,d_cs}, {sh,d_hs}, {sw,d_ws}}}, true) ||
        (!fill_en && (!src || !fits_layout(src_buf_bytes / elem_bytes,
                                          {{{sn,s_ns}, {sc,s_cs}, {sh,s_hs}, {sw,s_ws}}}, false))))
        return invalid(err, "Invalid GDMA tensor buffer span or stride");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);
    if ((!fill_en && !impl_->ensure_dev(0, src_buf_bytes, err)) ||
        !impl_->ensure_dev(1, dst_buf_bytes, err)) {
        return false;
    }
    if (!fill_en && src && !impl_->upload(0, src, src_buf_bytes, pinned, err)) return false;
    if (!impl_->upload(1, dst, dst_buf_bytes, pinned, err)) return false;

    CUdeviceptr dS = !fill_en ? impl_->d_buf[0].dev : 0ULL;
    CUdeviceptr dD = impl_->d_buf[1].dev;
    uint32_t fe = fill_en ? 1u : 0u;
    void* params[] = {
        &dS, &dD,
        &sn, &sc, &sh, &sw,
        &s_ns, &s_cs, &s_hs, &s_ws,
        &d_ns, &d_cs, &d_hs, &d_ws,
        &elem_bytes, &fe, &fill_val
    };
    const uint32_t total = sn * sc * sh * sw;
    const uint32_t gx = div_up(total, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_gdma_tensor, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_gdma_tensor_kernel) failed";
        return false;
    }
    if (!impl_->download(1, dst, dst_buf_bytes, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_gdma_gather(const void* src, size_t src_buf_bytes,
                                     const uint32_t* indices, size_t idx_count,
                                     void* dst, size_t dst_buf_bytes,
                                     uint32_t dst_c, uint32_t dst_h, uint32_t dst_w,
                                     uint32_t src_c, uint32_t src_h,
                                     uint32_t idx_c, uint32_t idx_h,
                                     uint32_t src_cs, uint32_t src_hs,
                                     uint32_t dst_cs, uint32_t dst_hs,
                                     uint32_t idx_cs, uint32_t start_point,
                                     uint32_t elem_bytes, bool fill_en, uint32_t fill_val,
                                     std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    const uint32_t nc = idx_c == 1 ? 1 : dst_c;
    const uint32_t nh = idx_h == 1 ? 1 : dst_h;
    if (!src || !indices || !dst || !valid_width(elem_bytes) || !elements_fit({dst_c, dst_h, dst_w}) ||
        (src_c != 1 && src_c < dst_c) || idx_c < nc || idx_h < nh || idx_count > SIZE_MAX / sizeof(uint32_t) ||
        !fits_layout(idx_count, {{{nc,idx_cs}, {nh,1}, {1,0}, {1,0}}}, false) ||
        !fits_layout(src_buf_bytes / elem_bytes,
                     {{{std::min(src_c, dst_c),src_cs}, {src_h,src_hs}, {dst_w,1}, {1,0}}}, false) ||
        !fits_layout(dst_buf_bytes / elem_bytes,
                     {{{dst_c,dst_cs}, {dst_h,dst_hs}, {dst_w,1}, {1,0}}}, true))
        return invalid(err, "Invalid GDMA gather buffer span or index layout");
    if (!fill_en) {
        for (uint32_t c = 0; c < nc; ++c) {
            for (uint32_t h = 0; h < nh; ++h) {
                const uint32_t idx = indices[static_cast<size_t>(c) * idx_cs + h];
                if (idx < start_point || idx - start_point >= src_h) return invalid(err, "Gather index out of bounds");
            }
        }
    }
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t idx_bytes = idx_count * sizeof(uint32_t);
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);
    if (!impl_->ensure_dev(0, src_buf_bytes, err) ||
        !impl_->ensure_dev(1, idx_bytes, err) ||
        !impl_->ensure_dev(2, dst_buf_bytes, err)) {
        return false;
    }
    if (!impl_->upload(0, src, src_buf_bytes, pinned, err)) return false;
    if (!impl_->upload(1, indices, idx_bytes, pinned, err)) return false;
    // Gather may leave padding between rows or channels untouched.
    if (!impl_->upload(2, dst, dst_buf_bytes, pinned, err)) return false;

    CUdeviceptr dS = impl_->d_buf[0].dev;
    CUdeviceptr dI = impl_->d_buf[1].dev;
    CUdeviceptr dD = impl_->d_buf[2].dev;
    uint32_t fe = fill_en ? 1u : 0u;
    void* params[] = {
        &dS, &dI, &dD,
        &dst_c, &dst_h, &dst_w, &src_c, &src_h, &idx_c, &idx_h,
        &src_cs, &src_hs, &dst_cs, &dst_hs, &idx_cs,
        &start_point, &elem_bytes, &fe, &fill_val
    };
    const uint32_t total = dst_c * dst_h * dst_w;
    const uint32_t gx = div_up(total, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_gdma_gather, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_gdma_gather_kernel) failed";
        return false;
    }
    if (!impl_->download(2, dst, dst_buf_bytes, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

bool SimCudaBackend::run_cdma_allreduce(void* dst, const void* src, uint32_t n_elems,
                                        CdmaReduceOp reduce_op, bool is_bf16,
                                        std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !impl_) {
        if (err) *err = "CUDA backend not active";
        return false;
    }
    if (!dst || !src || !n_elems || reduce_op > CdmaReduceOp::Add)
        return invalid(err, "Invalid CDMA operands or reduction");
    Impl::CtxGuard cg(*impl_, err);
    if (!cg.active) return false;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t n_b = static_cast<size_t>(n_elems) * (is_bf16 ? 2u : 4u);
    const bool pinned = (active_mem_mode_ == SimCudaMemMode::Streaming);
    if (!impl_->ensure_dev(0, n_b, err) || !impl_->ensure_dev(1, n_b, err)) return false;
    if (!impl_->upload(0, dst, n_b, pinned, err)) return false;
    if (!impl_->upload(1, src, n_b, pinned, err)) return false;

    CUdeviceptr dD = impl_->d_buf[0].dev;
    CUdeviceptr dS = impl_->d_buf[1].dev;
    uint32_t rop = static_cast<uint32_t>(reduce_op);
    uint32_t bf = is_bf16 ? 1u : 0u;
    void* params[] = {&dD, &dS, &n_elems, &rop, &bf};
    const uint32_t gx = div_up(n_elems, 256u);
    if (impl_->api.cuLaunchKernel(impl_->fn_cdma_allreduce, gx, 1u, 1u, 256u, 1u, 1u,
                                  0u, impl_->stream0, params, nullptr) != kCudaSuccess) {
        if (err) *err = "cuLaunchKernel(sim_cdma_allreduce_kernel) failed";
        return false;
    }
    if (!impl_->download(0, dst, n_b, pinned, err)) return false;
    impl_->kernels_launched++;
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_kernel_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return cg.finish();
}

} // namespace cv84x6::sim
