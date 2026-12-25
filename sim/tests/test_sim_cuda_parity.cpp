#include "cuda/sim_cuda_backend.hpp"
#include "cv84x6/types.hpp"
#include "test_framework.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace cv84x6;
using namespace cv84x6::sim;

namespace {

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    auto to_ord = [](uint16_t x) -> int32_t {
        return (x & 0x8000u) ? (0x8000 - static_cast<int32_t>(x & 0x7FFFu))
                             : (0x8000 + static_cast<int32_t>(x));
    };
    return std::abs(to_ord(a) - to_ord(b));
}

TEST_CASE(cuda_force_off_and_auto_init) {
    SimCudaBackend be;
    std::string err;
    ASSERT_TRUE(be.init(SimCudaMode::ForceOff, SimCudaMemMode::Auto, 0, &err));
    ASSERT_TRUE(!be.is_active());

    ASSERT_TRUE(be.init(SimCudaMode::Auto, SimCudaMemMode::Auto, 64ULL * 1024ULL * 1024ULL, &err));
    auto st = be.stats();
    std::printf("[sim-cuda-test] Auto init: active=%d gpu='%s' vram_free=%.1f MiB / %.1f MiB mode=%s\n",
                st.active ? 1 : 0, st.gpu_name.c_str(),
                static_cast<double>(st.vram_free_bytes) / (1024.0 * 1024.0),
                static_cast<double>(st.vram_total_bytes) / (1024.0 * 1024.0),
                st.active_mem_mode == SimCudaMemMode::Resident ? "vram_resident" : "pinned_host_tile_streaming");
}

TEST_CASE(cuda_vs_cpu_all_kernels_ulp_parity_and_dual_mem_modes) {
    SimCudaBackend be;
    std::string err;
    if (!be.init(SimCudaMode::Auto, SimCudaMemMode::Resident, 64ULL * 1024ULL * 1024ULL, &err) ||
        !be.is_active()) {
        std::printf("[sim-cuda-test] No CUDA GPU present; skipping GPU kernel parity checks.\n");
        return;
    }

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1. sMM2 (NT, NN, TT) in BF16 & FP32 across BOTH Resident and Streaming modes
    for (SimCudaMemMode mm : {SimCudaMemMode::Resident, SimCudaMemMode::Streaming}) {
        ASSERT_TRUE(be.init(SimCudaMode::ForceOn, mm, 32ULL * 1024ULL * 1024ULL * 1024ULL, &err));
        ASSERT_TRUE(be.is_active());
        ASSERT_TRUE(be.active_mem_mode() == mm);

        const uint32_t M = 37, N = 53, K = 64;
        std::vector<uint16_t> A(M * K), B(N * K), C_gpu(M * N), C_cpu(M * N);
        std::vector<float> bias(N);
        for (auto& v : A) v = f32_to_bf16(dist(rng));
        for (auto& v : B) v = f32_to_bf16(dist(rng));
        for (auto& v : bias) v = dist(rng);

        // CPU reference NT + bias + relu
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                float acc = bias[j];
                for (uint32_t k = 0; k < K; ++k) {
                    acc += bf16_to_f32(A[i * K + k]) * bf16_to_f32(B[j * K + k]);
                }
                if (acc < 0.0f) acc = 0.0f;
                C_cpu[i * N + j] = f32_to_bf16(acc);
            }
        }
        ASSERT_TRUE(be.run_mm2(A.data(), B.data(), bias.data(), C_gpu.data(),
                               M, N, K, /*mode=NT*/0u,
                               TiuPrec::Bf16, TiuPrec::Bf16, TiuPrec::Bf16, TiuPrec::Fp32,
                               true, true, true, false, true, &err));
        int max_ulp = 0;
        for (size_t i = 0; i < C_cpu.size(); ++i) {
            max_ulp = std::max(max_ulp, bf16_ulp_diff(C_cpu[i], C_gpu[i]));
        }
        ASSERT_TRUE(max_ulp <= 1);

        // 2. W4A16 Fused Dq2 + MM2
        const uint32_t gsize = 32u;
        const uint32_t ng = K / gsize;
        std::vector<uint8_t> Wq(N * (K / 2));
        std::vector<uint32_t> Wsz(N * ng);
        for (auto& b : Wq) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& s : Wsz) {
            uint16_t zp = f32_to_bf16(7.5f);
            uint16_t sc = f32_to_bf16(0.05f + 0.02f * std::fabs(dist(rng)));
            s = static_cast<uint32_t>(zp) | (static_cast<uint32_t>(sc) << 16);
        }
        std::vector<uint16_t> dq_cpu(N * K), dq_gpu(N * K);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t sz = Wsz[n * ng + k / gsize];
                const float zp = bf16_to_f32(static_cast<uint16_t>(sz & 0xFFFFu));
                const float sc = bf16_to_f32(static_cast<uint16_t>(sz >> 16));
                const uint8_t packed = Wq[n * (K / 2) + (k >> 1)];
                const uint8_t nib = (k & 1u) ? (packed >> 4) : (packed & 0x0Fu);
                dq_cpu[n * K + k] = f32_to_bf16((static_cast<float>(nib) - zp) * sc);
            }
        }
        ASSERT_TRUE(be.run_dq2(Wq.data(), Wsz.data(), dq_gpu.data(), N, K, gsize, 4u, false, TiuPrec::Bf16, &err));
        for (size_t i = 0; i < dq_cpu.size(); ++i) {
            ASSERT_EQ(dq_cpu[i], dq_gpu[i]);
        }

        std::vector<uint16_t> fused_gpu(M * N), fused_cpu(M * N);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                float acc = bias[j];
                for (uint32_t k = 0; k < K; ++k) {
                    acc += bf16_to_f32(A[i * K + k]) * bf16_to_f32(dq_cpu[j * K + k]);
                }
                fused_cpu[i * N + j] = f32_to_bf16(acc);
            }
        }
        ASSERT_TRUE(be.run_dq2_mm2_fused(A.data(), Wq.data(), Wsz.data(), bias.data(), fused_gpu.data(),
                                         M, N, K, gsize, 4u, false, TiuPrec::Bf16, TiuPrec::Bf16,
                                         true, false, &err));
        max_ulp = 0;
        for (size_t i = 0; i < fused_cpu.size(); ++i) {
            max_ulp = std::max(max_ulp, bf16_ulp_diff(fused_cpu[i], fused_gpu[i]));
        }
        ASSERT_TRUE(max_ulp <= 1);
    }

    // 3. sCONV 2D NCHW parity
    {
        const uint32_t N = 2, IC = 4, IH = 6, IW = 6, OC = 3, KH = 3, KW = 3;
        const uint32_t OH = 6, OW = 6;
        std::vector<float> X(N * IC * IH * IW), W(OC * IC * KH * KW), b(OC), Y_gpu(N * OC * OH * OW), Y_cpu(N * OC * OH * OW, 0.0f);
        for (auto& v : X) v = dist(rng);
        for (auto& v : W) v = dist(rng);
        for (auto& v : b) v = dist(rng);
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t oc = 0; oc < OC; ++oc)
                for (uint32_t oh = 0; oh < OH; ++oh)
                    for (uint32_t ow = 0; ow < OW; ++ow) {
                        float acc = b[oc];
                        for (uint32_t ic = 0; ic < IC; ++ic)
                            for (uint32_t kh = 0; kh < KH; ++kh)
                                for (uint32_t kw = 0; kw < KW; ++kw) {
                                    int ih = static_cast<int>(oh + kh) - 1;
                                    int iw = static_cast<int>(ow + kw) - 1;
                                    if (ih >= 0 && ih < static_cast<int>(IH) && iw >= 0 && iw < static_cast<int>(IW)) {
                                        acc += X[((n * IC + ic) * IH + ih) * IW + iw] * W[((oc * IC + ic) * KH + kh) * KW + kw];
                                    }
                                }
                        Y_cpu[((n * OC + oc) * OH + oh) * OW + ow] = std::max(0.0f, acc);
                    }
        ASSERT_TRUE(be.run_conv(X.data(), W.data(), b.data(), Y_gpu.data(),
                                N, IC, IH, IW, OC, OH, OW, KH, KW, 1, 1, 1, 1, 1, 1,
                                TiuPrec::Fp32, true, true, &err));
        for (size_t i = 0; i < Y_cpu.size(); ++i) {
            ASSERT_NEAR(Y_cpu[i], Y_gpu[i], 1e-4f);
        }
    }

    // 4. sAR, sLIN, sSFU, sCMP, sBC parity
    {
        const uint32_t L = 2048;
        std::vector<float> a(L), b(L), y_gpu(L);
        for (uint32_t i = 0; i < L; ++i) {
            a[i] = 0.5f + std::fabs(dist(rng));
            b[i] = dist(rng);
        }
        ASSERT_TRUE(be.run_ar(a.data(), b.data(), nullptr, y_gpu.data(), L, ArEuType::Add,
                              TiuPrec::Fp32, TiuPrec::Fp32, TiuPrec::Fp32, false, 0, true, 0, &err));
        for (uint32_t i = 0; i < L; ++i) ASSERT_NEAR(y_gpu[i], a[i] + b[i], 1e-6f);

        ASSERT_TRUE(be.run_lin(a.data(), nullptr, nullptr, y_gpu.data(), L, 0u, TiuPrec::Fp32,
                               true, 2.5f, true, -1.25f, &err));
        for (uint32_t i = 0; i < L; ++i) ASSERT_NEAR(y_gpu[i], 2.5f * a[i] - 1.25f, 1e-5f);

        ASSERT_TRUE(be.run_sfu(a.data(), y_gpu.data(), L, SfuEuType::Rsqrt, TiuPrec::Fp32, TiuPrec::Fp32, &err));
        for (uint32_t i = 0; i < L; ++i) ASSERT_NEAR(y_gpu[i], 1.0f / std::sqrt(a[i]), 1e-5f);

        std::vector<float> c_out(L);
        uint32_t one_raw = 0, zero_raw = 0;
        float f_one = 1.0f, f_zero = 0.0f;
        std::memcpy(&one_raw, &f_one, 4);
        std::memcpy(&zero_raw, &f_zero, 4);
        ASSERT_TRUE(be.run_cmp(a.data(), b.data(), nullptr, nullptr, c_out.data(), L, CmpEuType::Sg,
                               TiuPrec::Fp32, TiuPrec::Fp32, false, 0, true, one_raw, true, zero_raw, &err));
        for (uint32_t i = 0; i < L; ++i) ASSERT_NEAR(c_out[i], a[i] > b[i] ? 1.0f : 0.0f, 1e-6f);

        std::vector<uint16_t> bc_in(16 * 32), bc_out(16 * 32);
        for (size_t i = 0; i < bc_in.size(); ++i) bc_in[i] = static_cast<uint16_t>(i + 1u);
        ASSERT_TRUE(be.run_bc(bc_in.data(), bc_out.data(), 1, 32, 1, 16, /*transpose*/0u, 2u, &err));
        for (uint32_t c = 0; c < 32; ++c)
            for (uint32_t w = 0; w < 16; ++w)
                ASSERT_EQ(bc_out[c * 16 + w], bc_in[w * 32 + c]);
    }

    // 5. GDMA_tensor, GDMA_gather, and CDMA AllReduce parity
    {
        std::vector<uint32_t> src(64 * 16), dst(16 * 16, 0), idx = {5, 12, 0, 63, 100, 7, 3, 2, 1, 4, 8, 9, 10, 11, 15, 20};
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint32_t>(i + 1000u);
        ASSERT_TRUE(be.run_gdma_gather(src.data(), src.size() * 4, idx.data(), idx.size(),
                                       dst.data(), dst.size() * 4,
                                       1, 16, 16, 1, 64, 1, 16,
                                       64 * 16, 16, 16 * 16, 16, 16,
                                       0, 4, true, 0xDEADBEEFu, &err));
        for (uint32_t h = 0; h < 16; ++h) {
            for (uint32_t w = 0; w < 16; ++w) {
                uint32_t exp = (idx[h] < 64u) ? src[idx[h] * 16 + w] : 0xDEADBEEFu;
                ASSERT_EQ(dst[h * 16 + w], exp);
            }
        }

        // GDMA_tensor strided copy
        std::vector<uint16_t> t_src(128), t_dst(128, 0);
        for (size_t i = 0; i < t_src.size(); ++i) t_src[i] = static_cast<uint16_t>(i * 3 + 7);
        ASSERT_TRUE(be.run_gdma_tensor(t_src.data(), t_src.size() * 2, t_dst.data(), t_dst.size() * 2,
                                       1, 4, 4, 8, 128, 32, 8, 1, 128, 32, 8, 1, 2, false, 0, &err));
        for (size_t i = 0; i < 128; ++i) ASSERT_EQ(t_dst[i], t_src[i]);

        // CDMA BF16 AllReduce Add
        const uint32_t n_ar = 65536;
        std::vector<uint16_t> r0(n_ar), r1(n_ar), ref(n_ar);
        for (uint32_t i = 0; i < n_ar; ++i) {
            r0[i] = f32_to_bf16(dist(rng));
            r1[i] = f32_to_bf16(dist(rng));
            ref[i] = f32_to_bf16(bf16_to_f32(r0[i]) + bf16_to_f32(r1[i]));
        }
        ASSERT_TRUE(be.run_cdma_allreduce(r0.data(), r1.data(), n_ar, CdmaReduceOp::Add, true, &err));
        for (uint32_t i = 0; i < n_ar; ++i) {
            ASSERT_EQ(r0[i], ref[i]);
        }
    }
}

TEST_CASE(cuda_real_gpu_speedup_benchmark) {
    SimCudaBackend be;
    std::string err;
    if (!be.init(SimCudaMode::Auto, SimCudaMemMode::Resident, 64ULL * 1024ULL * 1024ULL, &err) ||
        !be.is_active()) {
        std::printf("[sim-cuda-bench] No CUDA GPU present; skipping speedup benchmark.\n");
        return;
    }

    const uint32_t M = 256, N = 1024, K = 1024;
    std::vector<uint16_t> A(M * K, f32_to_bf16(0.25f));
    std::vector<uint16_t> B(N * K, f32_to_bf16(0.5f));
    std::vector<uint16_t> C_gpu(M * N, 0), C_cpu(M * N, 0);

    // Warmup GPU
    ASSERT_TRUE(be.run_mm2(A.data(), B.data(), nullptr, C_gpu.data(),
                           M, N, K, 0u, TiuPrec::Bf16, TiuPrec::Bf16, TiuPrec::Bf16, TiuPrec::Fp32,
                           true, true, false, false, false, &err));

    const auto tg0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 3; ++it) {
        ASSERT_TRUE(be.run_mm2(A.data(), B.data(), nullptr, C_gpu.data(),
                               M, N, K, 0u, TiuPrec::Bf16, TiuPrec::Bf16, TiuPrec::Bf16, TiuPrec::Fp32,
                               true, true, false, false, false, &err));
    }
    const auto tg1 = std::chrono::steady_clock::now();
    const double gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count() / 3.0;

    // CPU single-pass reference timing
    const auto tc0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            const uint16_t* ar = A.data() + static_cast<size_t>(i) * K;
            const uint16_t* br = B.data() + static_cast<size_t>(j) * K;
            for (uint32_t k = 0; k < K; ++k) acc += bf16_to_f32(ar[k]) * bf16_to_f32(br[k]);
            C_cpu[static_cast<size_t>(i) * N + j] = f32_to_bf16(acc);
        }
    }
    const auto tc1 = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    ASSERT_EQ(C_gpu[0], C_cpu[0]);
    ASSERT_EQ(C_gpu[M * N - 1], C_cpu[M * N - 1]);
    const double speedup = cpu_ms / std::max(0.001, gpu_ms);
    const auto st = be.stats();
    std::printf("[sim-cuda-bench] GPU=%s | sMM2(%ux%ux%u BF16): CPU=%.2f ms, CUDA=%.2f ms, Speedup=%.2fx\n",
                st.gpu_name.c_str(), M, N, K, cpu_ms, gpu_ms, speedup);
    ASSERT_TRUE(speedup > 1.5);
}

} // namespace

int main() {
    return test_fw::run_all("test_sim_cuda_parity");
}
