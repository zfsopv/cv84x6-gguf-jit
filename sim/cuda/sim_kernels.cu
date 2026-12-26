// CV84X6 Simulator CUDA Acceleration Kernels
// Compiles cleanly with BOTH:
//   1. clang++ -S -O3 --cuda-gpu-arch=sm_75 -x cuda --cuda-device-only -nocudalib -nocudainc
//   2. nvcc -ptx -O3 -arch=sm_75
// SPDX-License-Identifier: Apache-2.0

#if !defined(__NVCC__)
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __syncthreads() asm volatile("bar.sync 0;" ::: "memory")
#define SIM_BID_X() __nvvm_read_ptx_sreg_ctaid_x()
#define SIM_BID_Y() __nvvm_read_ptx_sreg_ctaid_y()
#define SIM_BID_Z() __nvvm_read_ptx_sreg_ctaid_z()
#define SIM_BDIM_X() __nvvm_read_ptx_sreg_ntid_x()
#define SIM_BDIM_Y() __nvvm_read_ptx_sreg_ntid_y()
#define SIM_TID_X() __nvvm_read_ptx_sreg_tid_x()
#define SIM_TID_Y() __nvvm_read_ptx_sreg_tid_y()
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
#else
#include <stdint.h>
#define SIM_BID_X() blockIdx.x
#define SIM_BID_Y() blockIdx.y
#define SIM_BID_Z() blockIdx.z
#define SIM_BDIM_X() blockDim.x
#define SIM_BDIM_Y() blockDim.y
#define SIM_TID_X() threadIdx.x
#define SIM_TID_Y() threadIdx.y
#endif

__device__ static inline float u32_as_f32(uint32_t u) {
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

__device__ static inline uint32_t f32_as_u32(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    return v.u;
}

__device__ static inline float bf16_to_f32_dev(uint16_t b) {
    return u32_as_f32(static_cast<uint32_t>(b) << 16);
}

__device__ static inline uint16_t f32_to_bf16_dev(float x) {
    uint32_t u = f32_as_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ static inline float rsqrt_f32_dev(float x) {
    // Newton refinement turns both 0 * inf and inf * 0 into NaN. Match
    // 1 / sqrt(x) including signed zero, infinities and subnormal inputs.
    float root, y;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(root) : "f"(x));
    asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(1.0f), "f"(root));
    return y;
}

__device__ static inline float exp_f32_dev(float x) {
    // exp(x) = 2^(x * log2(e)) using PTX ex2.approx, preserving infinities
    const float kLog2E = 1.4426950408889634f;
    float t = x * kLog2E;
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(t));
    return y;
}

__device__ static inline float load_elem_f32(const uint8_t* ptr, uint64_t idx, uint32_t prec, uint32_t is_signed) {
    if (prec == 2u) { // FP32
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    if (prec == 1u) { // BF16
        return bf16_to_f32_dev(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
    if (prec == 0u) { // INT8 / UINT8
        if (is_signed) return static_cast<float>(reinterpret_cast<const int8_t*>(ptr)[idx]);
        return static_cast<float>(ptr[idx]);
    }
    if (prec == 3u) { // INT16 / UINT16
        if (is_signed) return static_cast<float>(reinterpret_cast<const int16_t*>(ptr)[idx]);
        return static_cast<float>(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
    if (prec == 4u) { // INT32 / UINT32
        if (is_signed) return static_cast<float>(reinterpret_cast<const int32_t*>(ptr)[idx]);
        return static_cast<float>(reinterpret_cast<const uint32_t*>(ptr)[idx]);
    }
    return 0.0f;
}

__device__ static inline uint32_t load_bits(const uint8_t* src, uint32_t i, uint32_t prec) {
    if (prec == 0) return src[i];
    if (prec == 1 || prec == 3) return reinterpret_cast<const uint16_t*>(src)[i];
    return reinterpret_cast<const uint32_t*>(src)[i];
}

__device__ static inline void store_bits(uint8_t* dst, uint32_t i, uint32_t prec, uint32_t val) {
    if (prec == 0) dst[i] = static_cast<uint8_t>(val);
    else if (prec == 1 || prec == 3) reinterpret_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(val);
    else reinterpret_cast<uint32_t*>(dst)[i] = val;
}

__device__ static inline int32_t signed_elem(uint32_t bits, uint32_t prec) {
    if (prec == 0) return static_cast<int8_t>(bits);
    if (prec == 3) return static_cast<int16_t>(bits);
    return static_cast<int32_t>(bits);
}

__device__ static inline float to_f32(uint32_t bits, uint32_t prec) {
    if (prec == 2) return u32_as_f32(bits);
    if (prec == 1) return bf16_to_f32_dev(static_cast<uint16_t>(bits));
    return static_cast<float>(signed_elem(bits, prec));
}

__device__ static inline void store_elem_f32(uint8_t* ptr, uint64_t idx, float val, uint32_t prec) {
    if (prec == 2u) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (prec == 1u) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_dev(val);
    } else {
        // Round to nearest even, saturate, and map NaN to zero (CPU float_to_raw).
        int32_t i = 0;
        if (val == val) asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i) : "f"(val));
        if (prec == 0u) {
            reinterpret_cast<int8_t*>(ptr)[idx] = static_cast<int8_t>(i < -128 ? -128 : (i > 127 ? 127 : i));
        } else if (prec == 3u) {
            reinterpret_cast<int16_t*>(ptr)[idx] = static_cast<int16_t>(i < -32768 ? -32768 : (i > 32767 ? 32767 : i));
        } else {
            reinterpret_cast<int32_t*>(ptr)[idx] = i;
        }
    }
}

// ============================================================================
// 1. sMM2 Tiled Shared-Memory GEMM (NN / NT / TT, BF16 / FP32 / INT8)
//    mode: 0 = NT (A[M,K] * B[N,K]^T), 1 = NN (A[M,K] * B[K,N]), 2 = TT (A[K,M]^T * B[N,K]^T)
// ============================================================================
extern "C" __global__ void sim_mm2_kernel(
    const uint8_t* A,
    const uint8_t* B,
    const uint8_t* bias,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t mode,
    uint32_t a_prec,
    uint32_t b_prec,
    uint32_t r_prec,
    uint32_t bias_prec,
    uint32_t a_signed,
    uint32_t b_signed,
    uint32_t has_bias,
    uint32_t res_add,
    uint32_t do_relu)
{
    __shared__ float As[16][16];
    __shared__ float Bs[16][17];

    const uint32_t tx = SIM_TID_X();
    const uint32_t ty = SIM_TID_Y();
    const uint32_t row = SIM_BID_Y() * 16u + ty;
    const uint32_t col = SIM_BID_X() * 16u + tx;

    float acc = 0.0f;
    if (row < M && col < N) {
        if (res_add) {
            acc = load_elem_f32(C, static_cast<uint64_t>(row) * N + col, r_prec, 1u);
        }
        if (has_bias && bias != nullptr) {
            acc += load_elem_f32(bias, col, bias_prec, 1u);
        }
    }

    const uint32_t num_tiles = K / 16u + (K % 16u != 0);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint32_t k_a = t * 16u + tx;
        const uint32_t k_b = t * 16u + ty;

        float av = 0.0f;
        if (row < M && k_a < K) {
            if (mode == 2u) { // TT: A is [K, M]
                av = load_elem_f32(A, static_cast<uint64_t>(k_a) * M + row, a_prec, a_signed);
            } else {          // NT or NN: A is [M, K]
                av = load_elem_f32(A, static_cast<uint64_t>(row) * K + k_a, a_prec, a_signed);
            }
        }
        As[ty][tx] = av;

        // NT/TT store B with K contiguous. Have adjacent lanes load adjacent
        // values and transpose inside padded shared memory (including edge tiles).
        if (mode == 1u) {
            Bs[ty][tx] = (col < N && k_b < K)
                ? load_elem_f32(B, static_cast<uint64_t>(k_b) * N + col, b_prec, b_signed) : 0.0f;
        } else {
            const uint32_t n = SIM_BID_X() * 16u + ty;
            Bs[tx][ty] = (n < N && k_a < K)
                ? load_elem_f32(B, static_cast<uint64_t>(n) * K + k_a, b_prec, b_signed) : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (do_relu && acc < 0.0f) acc = 0.0f;
        store_elem_f32(C, static_cast<uint64_t>(row) * N + col, acc, r_prec);
    }
}

// ============================================================================
// 2. sRQ_sDQ (Dq2) Standalone Group Dequantize (INT4/UINT4/INT8/UINT8 -> BF16/FP32)
// ============================================================================
extern "C" __global__ void sim_dq2_kernel(
    const uint8_t* q_in,
    const uint32_t* sz_in,
    uint8_t* out,
    uint32_t rows,
    uint32_t W,
    uint32_t gsize,
    uint32_t q_bits,
    uint32_t q_signed,
    uint32_t out_prec)
{
    const uint32_t idx = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    const uint32_t total = rows * W;
    if (idx >= total) return;

    const uint32_t r = idx / W;
    const uint32_t w = idx - r * W;
    const uint32_t ng = W / gsize + (W % gsize != 0);
    const uint32_t g = w / gsize;

    const uint32_t sz_raw = sz_in[static_cast<uint64_t>(r) * ng + g];
    const float zp = bf16_to_f32_dev(static_cast<uint16_t>(sz_raw & 0xFFFFu));
    const float sc = bf16_to_f32_dev(static_cast<uint16_t>((sz_raw >> 16) & 0xFFFFu));

    float qf = 0.0f;
    if (q_bits == 4u) {
        const uint64_t row_bytes = (static_cast<uint64_t>(W) + 1ULL) >> 1;
        const uint8_t packed = q_in[static_cast<uint64_t>(r) * row_bytes + (w >> 1)];
        const uint8_t nib = (w & 1u) ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
        if (q_signed && (nib & 0x08u)) {
            qf = static_cast<float>(static_cast<int8_t>(nib | 0xF0u));
        } else {
            qf = static_cast<float>(nib);
        }
    } else {
        const uint8_t b = q_in[static_cast<uint64_t>(r) * W + w];
        qf = q_signed ? static_cast<float>(static_cast<int8_t>(b)) : static_cast<float>(b);
    }

    const float val = (qf - zp) * sc;
    store_elem_f32(out, idx, val, out_prec);
}

// ============================================================================
// 3. Fused W4A16 / W8A16 Dequantize + GEMM (A[M,K] * dequant(Wq[N,K])^T)
// ============================================================================
extern "C" __global__ void sim_dq2_mm2_fused_kernel(
    const uint8_t* A,
    const uint8_t* Wq,
    const uint32_t* Wsz,
    const uint8_t* bias,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t gsize,
    uint32_t q_bits,
    uint32_t q_signed,
    uint32_t a_prec,
    uint32_t r_prec,
    uint32_t has_bias,
    uint32_t res_add)
{
    __shared__ float As[16][16];
    __shared__ float Bs[16][17];

    const uint32_t tx = SIM_TID_X();
    const uint32_t ty = SIM_TID_Y();
    const uint32_t row = SIM_BID_Y() * 16u + ty;
    const uint32_t col = SIM_BID_X() * 16u + tx;

    const uint32_t ng = K / gsize + (K % gsize != 0);
    const uint64_t w_row_bytes = (q_bits == 4u) ? ((static_cast<uint64_t>(K) + 1ULL) >> 1) : static_cast<uint64_t>(K);

    float acc = 0.0f;
    if (row < M && col < N) {
        if (res_add) acc = load_elem_f32(C, static_cast<uint64_t>(row) * N + col, r_prec, 1u);
        if (has_bias && bias != nullptr) acc += load_elem_f32(bias, col, 2u, 1u);
    }

    const uint32_t num_tiles = K / 16u + (K % 16u != 0);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint32_t k_a = t * 16u + tx;
        const uint32_t n = SIM_BID_X() * 16u + ty;

        As[ty][tx] = (row < M && k_a < K)
                         ? load_elem_f32(A, static_cast<uint64_t>(row) * K + k_a, a_prec, 1u)
                         : 0.0f;

        float wv = 0.0f;
        if (n < N && k_a < K) {
            const uint32_t g = k_a / gsize;
            const uint32_t sz_raw = Wsz[static_cast<uint64_t>(n) * ng + g];
            const float zp = bf16_to_f32_dev(static_cast<uint16_t>(sz_raw & 0xFFFFu));
            const float sc = bf16_to_f32_dev(static_cast<uint16_t>((sz_raw >> 16) & 0xFFFFu));
            float qf = 0.0f;
            if (q_bits == 4u) {
                const uint8_t packed = Wq[static_cast<uint64_t>(n) * w_row_bytes + (k_a >> 1)];
                const uint8_t nib = (k_a & 1u) ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
                if (q_signed && (nib & 0x08u)) {
                    qf = static_cast<float>(static_cast<int8_t>(nib | 0xF0u));
                } else {
                    qf = static_cast<float>(nib);
                }
            } else {
                const uint8_t b = Wq[static_cast<uint64_t>(n) * w_row_bytes + k_a];
                qf = q_signed ? static_cast<float>(static_cast<int8_t>(b)) : static_cast<float>(b);
            }
            // Match exact BF16 intermediate quantization of Dq2 -> Mm2 when desired
            wv = bf16_to_f32_dev(f32_to_bf16_dev((qf - zp) * sc));
        }
        Bs[tx][ty] = wv;

        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        store_elem_f32(C, static_cast<uint64_t>(row) * N + col, acc, r_prec);
    }
}

// ============================================================================
// 4. sCONV 2D/1D Convolution (NCHW, BF16/FP32/INT8)
// ============================================================================
extern "C" __global__ void sim_conv_kernel(
    const uint8_t* X,
    const uint8_t* W,
    const uint8_t* bias,
    uint8_t* Y,
    uint32_t N, uint32_t IC, uint32_t IH, uint32_t IW,
    uint32_t OC, uint32_t OH, uint32_t OW,
    uint32_t KH, uint32_t KW,
    uint32_t sh, uint32_t sw,
    uint32_t ph, uint32_t pw,
    uint32_t dh, uint32_t dw,
    uint32_t prec,
    uint32_t has_bias,
    uint32_t do_relu)
{
    const uint32_t idx = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    const uint32_t total = N * OC * OH * OW;
    if (idx >= total) return;

    uint32_t tmp = idx;
    const uint32_t ow = tmp % OW; tmp /= OW;
    const uint32_t oh = tmp % OH; tmp /= OH;
    const uint32_t oc = tmp % OC; tmp /= OC;
    const uint32_t n = tmp;

    float acc = (has_bias && bias != nullptr) ? load_elem_f32(bias, oc, 2u, 1u) : 0.0f;
    for (uint32_t ic = 0; ic < IC; ++ic) {
        for (uint32_t kh = 0; kh < KH; ++kh) {
            const uint64_t base_h = static_cast<uint64_t>(oh) * sh;
            const uint64_t offset_h = static_cast<uint64_t>(kh) * dh;
            const uint64_t end_h = static_cast<uint64_t>(IH) + ph;
            if (base_h >= end_h || offset_h >= end_h - base_h || base_h + offset_h < ph) continue;
            const uint32_t ih = static_cast<uint32_t>(base_h + offset_h - ph);
            for (uint32_t kw = 0; kw < KW; ++kw) {
                const uint64_t base_w = static_cast<uint64_t>(ow) * sw;
                const uint64_t offset_w = static_cast<uint64_t>(kw) * dw;
                const uint64_t end_w = static_cast<uint64_t>(IW) + pw;
                if (base_w >= end_w || offset_w >= end_w - base_w || base_w + offset_w < pw) continue;
                const uint32_t iw = static_cast<uint32_t>(base_w + offset_w - pw);
                const uint64_t x_idx = ((static_cast<uint64_t>(n) * IC + ic) * IH + ih) * IW + iw;
                const uint64_t w_idx = ((static_cast<uint64_t>(oc) * IC + ic) * KH + kh) * KW + kw;
                acc += load_elem_f32(X, x_idx, prec, 1u) * load_elem_f32(W, w_idx, prec, 1u);
            }
        }
    }
    if (do_relu && acc < 0.0f) acc = 0.0f;
    store_elem_f32(Y, idx, acc, prec);
}

// ============================================================================
// 5. sAR Vector Arithmetic / Logic / Cast (op: ArEuType numeric code)
// ============================================================================
extern "C" __global__ void sim_ar_kernel(
    const uint8_t* A,
    const uint8_t* B,
    const uint8_t* C_in,
    uint8_t* Y,
    uint32_t n_elems,
    uint32_t op,
    uint32_t a_prec,
    uint32_t b_prec,
    uint32_t r_prec,
    uint32_t b_is_const,
    uint32_t b_const_raw,
    uint32_t c_is_const,
    uint32_t c_const_raw)
{
    const uint32_t i = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    if (i >= n_elems) return;

    const uint32_t av = load_bits(A, i, a_prec);
    if (op == 19u) { // Copy preserves all bits, including NaN payloads.
        store_bits(Y, i, r_prec, av);
        return;
    }
    const uint32_t bv = b_is_const ? b_const_raw : (B ? load_bits(B, i, b_prec) : 0);
    const uint32_t cv = c_is_const ? c_const_raw : (C_in ? load_bits(C_in, i, a_prec) : 0);
    if (a_prec != 1u && a_prec != 2u && r_prec != 1u && r_prec != 2u) {
        // Signed integer arithmetic must not lose low bits through FP32.
        const int64_t a = signed_elem(av, a_prec);
        const int64_t b = signed_elem(bv, b_prec);
        const int64_t c = signed_elem(cv, a_prec);
        int64_t r = a;
        if (op == 0 || op == 20 || op == 31) r = a * b;
        else if (op == 2 || op == 15) r = a + b;
        else if (op == 3 || op == 16) r = a - b;
        else if (op == 4) r = a < b ? b : a;
        else if (op == 5) r = a > b ? b : a;
        else if (op == 12) r = b ? a / b : 0;
        else if (op == 17) { r = a < b ? b : a; if (r > c) r = c; }
        else if (op == 18) r = signed_elem(load_bits(Y, i, r_prec), r_prec) + a * b;
        else if (op == 26) r = a < 0 ? -a : a;
        else if (op == 27) r = a < b ? b - a : a - b;
        if (op == 15 || op == 16 || op == 20) {
            const int64_t bound = 1LL << (r_prec == 0 ? 7 : r_prec == 3 ? 15 : 31);
            r = r < -bound ? -bound : (r >= bound ? bound - 1 : r);
        }
        store_bits(Y, i, r_prec, static_cast<uint32_t>(r));
        return;
    }
    const float a = to_f32(av, a_prec);
    const float b = to_f32(bv, b_prec);
    const float c = to_f32(cv, a_prec);
    float r = a;
    if (op == 0u || op == 20u || op == 31u) r = a * b;       // Mul / MulSatu / FuseMulCast
    else if (op == 2u || op == 15u)         r = a + b;       // Add / AddSatu
    else if (op == 3u || op == 16u)         r = a - b;       // Sub / SubSatu
    else if (op == 4u)                      r = (a < b) ? b : a; // Max
    else if (op == 5u)                      r = (a > b) ? b : a; // Min
    else if (op == 12u)                     r = a / b;       // Div
    else if (op == 17u) {                                    // Clamp
        r = (a < b) ? b : a;
        if (r > c) r = c;
    } else if (op == 18u) {                                  // Mac: Y = Y + A * B
        float cur = load_elem_f32(Y, i, r_prec, 1u);
        r = cur + a * b;
    } else if (op == 26u)                   r = (a < 0.0f) ? -a : a; // Abs
    else if (op == 27u) { float d = a - b;  r = (d < 0.0f) ? -d : d; } // FsubAbs
    // op == 14 (Cast) keeps r = a

    store_elem_f32(Y, i, r, r_prec);
}

// ============================================================================
// 6. sLIN Linear Transform (mode 0: y = a * x + b; mode 1: y = x * x + b)
// ============================================================================
extern "C" __global__ void sim_lin_kernel(
    const uint8_t* X,
    const uint8_t* A,
    const uint8_t* B,
    uint8_t* Y,
    uint32_t n_elems,
    uint32_t mode,
    uint32_t prec,
    uint32_t a_is_const,
    float a_const,
    uint32_t b_is_const,
    float b_const)
{
    const uint32_t i = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    if (i >= n_elems) return;

    const float x = load_elem_f32(X, i, prec, 1u);
    const float a = a_is_const ? a_const : load_elem_f32(A, i, prec, 1u);
    const float b = b_is_const ? b_const : load_elem_f32(B, i, prec, 1u);
    const float y = (mode == 1u) ? (x * x + b) : (a * x + b);
    store_elem_f32(Y, i, y, prec);
}

// ============================================================================
// 7. sSFU Special Functions (eu: 17=Rsqrt, 13/12=Exp/Taylor, 15=Normalize)
// ============================================================================
extern "C" __global__ void sim_sfu_kernel(
    const uint8_t* X,
    uint8_t* Y,
    uint32_t n_elems,
    uint32_t eu,
    uint32_t in_prec,
    uint32_t out_prec)
{
    const uint32_t i = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    if (i >= n_elems) return;

    const float x = load_elem_f32(X, i, in_prec, 1u);
    float y = x;
    if (eu == 17u) {
        y = rsqrt_f32_dev(x);
    } else if (eu == 13u || eu == 12u) {
        y = exp_f32_dev(x);
    } else if (eu == 15u) {
        y = x * rsqrt_f32_dev(x * x + 1e-12f);
    }
    store_elem_f32(Y, i, y, out_prec);
}

// ============================================================================
// 8. sCMP Compare & Select (eu: 24=Se, 23/22=Sg, 26/25=Sl)
// ============================================================================
extern "C" __global__ void sim_cmp_kernel(
    const uint8_t* op0,
    const uint8_t* op1,
    const uint8_t* op2,
    const uint8_t* op3,
    uint8_t* out,
    uint32_t n_elems,
    uint32_t eu,
    uint32_t cmp_prec,
    uint32_t sel_prec,
    uint32_t op1_is_const,
    uint32_t op1_const_raw,
    uint32_t op2_is_const,
    uint32_t op2_const_raw,
    uint32_t op3_is_const,
    uint32_t op3_const_raw)
{
    const uint32_t i = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    if (i >= n_elems) return;

    const uint32_t av = load_bits(op0, i, cmp_prec);
    const uint32_t bv = op1_is_const ? op1_const_raw : load_bits(op1, i, cmp_prec);
    const bool gt = eu == 22 || eu == 23;
    bool cond;
    if (cmp_prec == 1 || cmp_prec == 2) {
        const float a = to_f32(av, cmp_prec), b = to_f32(bv, cmp_prec);
        cond = eu == 24 ? a == b : (gt ? a > b : a < b);
    } else {
        const int32_t a = signed_elem(av, cmp_prec), b = signed_elem(bv, cmp_prec);
        cond = eu == 24 ? a == b : (gt ? a > b : a < b);
    }
    const uint32_t value = cond ? (op2_is_const ? op2_const_raw : load_bits(op2, i, sel_prec))
                                : (op3_is_const ? op3_const_raw : load_bits(op3, i, sel_prec));
    store_bits(out, i, sel_prec, value);
}

// ============================================================================
// 9. sCW_sBC Transpose / Broadcast (mode 0: 2D Transpose [C,W]->[W,C], mode 1: Broadcast [1,W]->[C,W])
// ============================================================================
extern "C" __global__ void sim_bc_kernel(
    const uint8_t* src,
    uint8_t* dst,
    uint32_t N,
    uint32_t C,
    uint32_t H,
    uint32_t W,
    uint32_t mode,
    uint32_t elem_bytes)
{
    const uint32_t idx = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    const uint32_t total = N * C * H * W;
    if (idx >= total) return;

    uint32_t tmp = idx;
    const uint32_t w = tmp % W; tmp /= W;
    const uint32_t h = tmp % H; tmp /= H;
    const uint32_t c = tmp % C; tmp /= C;
    const uint32_t n = tmp;

    uint64_t s_idx = 0;
    if (mode == 0u) {
        // CW/WC transpose: src has shape [N, W, H, C]
        s_idx = (((static_cast<uint64_t>(n) * W + w) * H + h) * C + c);
    } else {
        // Lane/Static broadcast: src has shape [N, 1, H, W]
        s_idx = ((static_cast<uint64_t>(n) * H + h) * W + w);
    }

    const uint64_t sb = s_idx * elem_bytes;
    const uint64_t db = static_cast<uint64_t>(idx) * elem_bytes;
    for (uint32_t k = 0; k < elem_bytes; ++k) {
        dst[db + k] = src[sb + k];
    }
}

// ============================================================================
// 10. GDMA_tensor Batch 4D Strided Copy / Constant Fill
// ============================================================================
extern "C" __global__ void sim_gdma_tensor_kernel(
    const uint8_t* src,
    uint8_t* dst,
    uint32_t sn, uint32_t sc, uint32_t sh, uint32_t sw,
    uint32_t s_ns, uint32_t s_cs, uint32_t s_hs, uint32_t s_ws,
    uint32_t d_ns, uint32_t d_cs, uint32_t d_hs, uint32_t d_ws,
    uint32_t elem_bytes,
    uint32_t fill_en,
    uint32_t fill_val)
{
    const uint32_t idx = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    const uint32_t total = sn * sc * sh * sw;
    if (idx >= total) return;

    uint32_t tmp = idx;
    const uint32_t w = tmp % sw; tmp /= sw;
    const uint32_t h = tmp % sh; tmp /= sh;
    const uint32_t c = tmp % sc; tmp /= sc;
    const uint32_t n = tmp;

    const uint64_t d_off = (static_cast<uint64_t>(n) * d_ns + static_cast<uint64_t>(c) * d_cs +
                            static_cast<uint64_t>(h) * d_hs + static_cast<uint64_t>(w) * d_ws) * elem_bytes;
    if (fill_en) {
        const uint8_t* fv = reinterpret_cast<const uint8_t*>(&fill_val);
        for (uint32_t k = 0; k < elem_bytes; ++k) {
            dst[d_off + k] = fv[k];
        }
        return;
    }
    const uint64_t s_off = (static_cast<uint64_t>(n) * s_ns + static_cast<uint64_t>(c) * s_cs +
                            static_cast<uint64_t>(h) * s_hs + static_cast<uint64_t>(w) * s_ws) * elem_bytes;
    for (uint32_t k = 0; k < elem_bytes; ++k) {
        dst[d_off + k] = src[s_off + k];
    }
}

// ============================================================================
// 11. GDMA_gather Batch Indirect Row Gather (MoE Expert Weights / Indices)
// ============================================================================
extern "C" __global__ void sim_gdma_gather_kernel(
    const uint8_t* src,
    const uint32_t* indices,
    uint8_t* dst,
    uint32_t dst_c, uint32_t dst_h, uint32_t dst_w,
    uint32_t src_c, uint32_t src_h,
    uint32_t idx_c, uint32_t idx_h,
    uint32_t src_cs, uint32_t src_hs,
    uint32_t dst_cs, uint32_t dst_hs,
    uint32_t idx_cs,
    uint32_t start_point,
    uint32_t elem_bytes,
    uint32_t fill_en,
    uint32_t fill_val)
{
    const uint32_t idx = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    const uint32_t total = dst_c * dst_h * dst_w;
    if (idx >= total) return;

    uint32_t tmp = idx;
    const uint32_t w = tmp % dst_w; tmp /= dst_w;
    const uint32_t h = tmp % dst_h; tmp /= dst_h;
    const uint32_t c = tmp;

    const uint32_t ic = (idx_c == 1u) ? 0u : c;
    const uint32_t ih = (idx_h == 1u) ? 0u : h;
    const uint32_t sc = (src_c == 1u) ? 0u : c;

    const uint32_t raw_idx = indices[static_cast<uint64_t>(ic) * idx_cs + ih];
    const uint64_t d_off = (static_cast<uint64_t>(c) * dst_cs + static_cast<uint64_t>(h) * dst_hs + w) * elem_bytes;

    if (raw_idx < start_point || (raw_idx - start_point) >= src_h) {
        const uint8_t* fv = reinterpret_cast<const uint8_t*>(&fill_val);
        for (uint32_t k = 0; k < elem_bytes; ++k) {
            dst[d_off + k] = fill_en ? fv[k] : 0u;
        }
        return;
    }

    const uint32_t sh = raw_idx - start_point;
    const uint64_t s_off = (static_cast<uint64_t>(sc) * src_cs + static_cast<uint64_t>(sh) * src_hs + w) * elem_bytes;
    for (uint32_t k = 0; k < elem_bytes; ++k) {
        dst[d_off + k] = src[s_off + k];
    }
}

// ============================================================================
// 12. Multi-Chip CDMA AllReduce (BF16 / FP32: Add / Max / Min / Mul / Nop)
//     reduce_op: 0=Nop(copy src), 1=Mul, 2=Max, 3=Min, 4=Add
//     is_bf16: 1=BF16 (FP32 accumulate + RNE BF16), 0=FP32
// ============================================================================
extern "C" __global__ void sim_cdma_allreduce_kernel(
    uint8_t* dst,
    const uint8_t* src,
    uint32_t n_elems,
    uint32_t reduce_op,
    uint32_t is_bf16)
{
    const uint32_t i = SIM_BID_X() * SIM_BDIM_X() + SIM_TID_X();
    if (i >= n_elems) return;

    if (is_bf16) {
        uint16_t* d = reinterpret_cast<uint16_t*>(dst);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
        if (reduce_op == 0u) {
            d[i] = s[i];
            return;
        }
        const float a = bf16_to_f32_dev(d[i]);
        const float b = bf16_to_f32_dev(s[i]);
        float r = a;
        if (reduce_op == 4u) r = a + b;
        else if (reduce_op == 2u) r = (a < b) ? b : a;
        else if (reduce_op == 3u) r = (a > b) ? b : a;
        else if (reduce_op == 1u) r = a * b;
        d[i] = f32_to_bf16_dev(r);
    } else {
        float* d = reinterpret_cast<float*>(dst);
        const float* s = reinterpret_cast<const float*>(src);
        if (reduce_op == 0u) {
            d[i] = s[i];
            return;
        }
        const float a = d[i];
        const float b = s[i];
        float r = a;
        if (reduce_op == 4u) r = a + b;
        else if (reduce_op == 2u) r = (a < b) ? b : a;
        else if (reduce_op == 3u) r = (a > b) ? b : a;
        else if (reduce_op == 1u) r = a * b;
        d[i] = r;
    }
}
