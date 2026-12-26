#pragma once

#include "../sim_profile.hpp"
#include "cv84x6/isa.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace cv84x6::sim {

struct CudaBackendStats {
    bool available = false;
    bool active = false;
    bool using_cublas = false;
    std::string gpu_name;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_bytes = 0;
    SimCudaMemMode active_mem_mode = SimCudaMemMode::Streaming;
    uint64_t kernels_launched = 0;
    double total_kernel_ms = 0.0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    std::string init_message;
};

// Dynamic CUDA Driver API (libcuda.so.1) acceleration backend with zero CUDA SDK dependency
// (embedded clang nvptx64 or nvcc PTX + optional cuBLAS) and dual GPU memory modes:
//   - VramResident: persistent VRAM buffers when free VRAM fits virtual ION footprint;
//   - PinnedHostTileStreaming: pinned host staging + async tile streaming for 2 GiB GPUs
//     running 20-50+ GiB virtual multi-chip models.
class SimCudaBackend {
public:
    SimCudaBackend() = default;
    ~SimCudaBackend();

    SimCudaBackend(const SimCudaBackend&) = delete;
    SimCudaBackend& operator=(const SimCudaBackend&) = delete;

    // Initialize CUDA backend according to mode (auto|1|0) and memory mode.
    // Returns false and populates err when mode == ForceOn and CUDA cannot initialize.
    bool init(SimCudaMode mode, SimCudaMemMode mem_mode,
              uint64_t virtual_ion_footprint_bytes, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_active() const noexcept { return active_; }
    SimCudaMemMode active_mem_mode() const noexcept { return active_mem_mode_; }
    CudaBackendStats stats() const;

    // --- Accelerated Compute & DMA Primitives (exact ULP parity with CPU reference) ---

    // sMM2: mode 0=NT (A[M,K]*B[N,K]^T), 1=NN (A[M,K]*B[K,N]), 2=TT (A[K,M]^T*B[N,K]^T).
    bool run_mm2(const void* a, const void* b, const void* bias, void* c,
                 uint32_t M, uint32_t N, uint32_t K, uint32_t mode,
                 TiuPrec a_prec, TiuPrec b_prec, TiuPrec r_prec, TiuPrec bias_prec,
                 bool a_signed, bool b_signed, bool has_bias, bool res_add, bool do_relu,
                 std::string* err = nullptr);

    // sRQ_sDQ (Dq2): group dequantize INT4/UINT4/INT8/UINT8 -> BF16/FP32.
    bool run_dq2(const uint8_t* q_in, const uint32_t* sz_in, void* out,
                 uint32_t rows, uint32_t W, uint32_t gsize,
                 uint32_t q_bits, bool q_signed, TiuPrec out_prec,
                 std::string* err = nullptr);

    // Fused W4A16/W8A16 Dq2 + GEMM (streams weight tiles when in PinnedHostTileStreaming mode).
    bool run_dq2_mm2_fused(const void* a, const uint8_t* wq, const uint32_t* wsz,
                           const void* bias, void* c,
                           uint32_t M, uint32_t N, uint32_t K, uint32_t gsize,
                           uint32_t q_bits, bool q_signed,
                           TiuPrec a_prec, TiuPrec r_prec, bool has_bias, bool res_add,
                           std::string* err = nullptr);

    // sCONV: 2D/1D NCHW convolution.
    bool run_conv(const void* x, const void* w, const void* bias, void* y,
                  uint32_t N, uint32_t IC, uint32_t IH, uint32_t IW,
                  uint32_t OC, uint32_t OH, uint32_t OW,
                  uint32_t KH, uint32_t KW,
                  uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                  uint32_t dh, uint32_t dw, TiuPrec prec, bool has_bias, bool do_relu,
                  std::string* err = nullptr);

    // sAR: elementwise arithmetic/cast/clamp/mac.
    bool run_ar(const void* a, const void* b, const void* c_in, void* y,
                uint32_t n_elems, ArEuType op,
                TiuPrec a_prec, TiuPrec b_prec, TiuPrec r_prec,
                bool b_is_const, uint32_t b_const_raw,
                bool c_is_const, uint32_t c_const_raw,
                std::string* err = nullptr);

    // sLIN: linear transform (mode 0: a*x+b, mode 1: x*x+b).
    bool run_lin(const void* x, const void* a, const void* b, void* y,
                 uint32_t n_elems, uint32_t mode, TiuPrec prec,
                 bool a_is_const, float a_const, bool b_is_const, float b_const,
                 std::string* err = nullptr);

    // sSFU: special function (Rsqrt / Taylor Exp / Normalize).
    bool run_sfu(const void* x, void* y, uint32_t n_elems,
                 SfuEuType eu, TiuPrec in_prec, TiuPrec out_prec,
                 std::string* err = nullptr);

    // sCMP: compare and select.
    bool run_cmp(const void* op0, const void* op1, const void* op2, const void* op3, void* out,
                 uint32_t n_elems, CmpEuType eu, TiuPrec cmp_prec, TiuPrec sel_prec,
                 bool op1_const, uint32_t op1_raw,
                 bool op2_const, uint32_t op2_raw,
                 bool op3_const, uint32_t op3_raw,
                 std::string* err = nullptr);

    // sCW_sBC: transpose / broadcast.
    bool run_bc(const void* src, void* dst, uint32_t N, uint32_t C, uint32_t H, uint32_t W,
                uint32_t mode, uint32_t elem_bytes, std::string* err = nullptr);

    // GDMA_tensor: 4D strided tensor copy / constant fill.
    bool run_gdma_tensor(const void* src, size_t src_buf_bytes,
                         void* dst, size_t dst_buf_bytes,
                         uint32_t sn, uint32_t sc, uint32_t sh, uint32_t sw,
                         uint32_t s_ns, uint32_t s_cs, uint32_t s_hs, uint32_t s_ws,
                         uint32_t d_ns, uint32_t d_cs, uint32_t d_hs, uint32_t d_ws,
                         uint32_t elem_bytes, bool fill_en, uint32_t fill_val,
                         std::string* err = nullptr);

    // GDMA_gather: indirect row gather.
    bool run_gdma_gather(const void* src, size_t src_buf_bytes,
                         const uint32_t* indices, size_t idx_count,
                         void* dst, size_t dst_buf_bytes,
                         uint32_t dst_c, uint32_t dst_h, uint32_t dst_w,
                         uint32_t src_c, uint32_t src_h,
                         uint32_t idx_c, uint32_t idx_h,
                         uint32_t src_cs, uint32_t src_hs,
                         uint32_t dst_cs, uint32_t dst_hs,
                         uint32_t idx_cs, uint32_t start_point,
                         uint32_t elem_bytes, bool fill_en, uint32_t fill_val,
                         std::string* err = nullptr);

    // Multi-chip CDMA AllReduce (BF16 / FP32).
    bool run_cdma_allreduce(void* dst, const void* src, uint32_t n_elems,
                            CdmaReduceOp reduce_op, bool is_bf16,
                            std::string* err = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    void shutdown_locked() noexcept;
    std::atomic<bool> active_{false};
    std::atomic<SimCudaMemMode> active_mem_mode_{SimCudaMemMode::Streaming};
    mutable std::mutex mu_;
};

} // namespace cv84x6::sim
