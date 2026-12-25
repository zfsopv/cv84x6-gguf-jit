#include "cv84x6/jit_c2c.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cv84x6 {

void emit_c2c_allreduce_bf16_2chip(MultiCoreCmdBuffer& cmd,
                                   uint8_t ddr_tag,
                                   uint64_t src_off,
                                   uint64_t dst_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq,
                                   bool skip_start_barrier) {
    if (n_elems == 0u) return;
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_bf16_2chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_bf16_2chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    // Tile through CV84X6's 1 MiB on-chip L2 SRAM using <= 512 KiB BF16 per chunk.
    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 BF16 = 512 KiB
    constexpr uint64_t kL2HalfBytes = kL2SramSizeBytes / 2u; // 512 KiB ping-pong slot size
    static_assert(static_cast<uint64_t>(kMaxChunkElems) * 2ULL <= kL2HalfBytes,
                  "C2C AllReduce tile exceeds half L2 SRAM capacity");
    // For tiny decode payloads (<= 8 KiB), Core 3 alone stages DDR <-> L2 SRAM so both
    // 4-core GDMA-only barriers around the CDMA exchange are completely eliminated!
    constexpr uint32_t kSingleCoreCopyMaxElems = 4096u;

    auto next_barrier_msg = [&]() -> uint16_t {
        // Keep all-cores barrier IDs strictly in [0x18, kC2cGdmaBarrierBase), disjoint from
        // GDMA-only C2C barriers (0x2A..0x2B) and CDMA sync IDs (0x2C..0x2F).
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    // Synchronize all 4 cores (BDC + GDMA) before reading DDR partial sums into L2 SRAM
    // unless the caller already ended the preceding producer with an all-cores barrier.
    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    const uint32_t n_chunks = div_up(n_elems, kMaxChunkElems);
    const char* no_pp = std::getenv("CV84X6_NO_C2C_PINGPONG");
    const bool use_pingpong = (n_chunks >= 2u) && (!no_pp || no_pp[0] == '\0' || no_pp[0] == '0');

    auto emit_4core_stage = [&](uint32_t chunk_idx, uint64_t l2_addr) {
        const uint32_t elem_off = chunk_idx * kMaxChunkElems;
        const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
        const uint32_t q = chunk_elems / kCoreNum;
        const uint32_t rem = chunk_elems % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t cnt = q + (c < rem ? 1u : 0u);
            if (cnt == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
            const uint64_t ddr_byte = src_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte);
            dg.dst_addr = l2_addr + local_byte;
            cmd.core(c).emit_dma_general(dg);
        }
    };

    auto emit_4core_drain = [&](uint32_t chunk_idx, uint64_t l2_addr) {
        const uint32_t elem_off = chunk_idx * kMaxChunkElems;
        const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
        const uint32_t q = chunk_elems / kCoreNum;
        const uint32_t rem = chunk_elems % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t cnt = q + (c < rem ? 1u : 0u);
            if (cnt == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
            const uint64_t ddr_byte = dst_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = l2_addr + local_byte;
            dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte);
            cmd.core(c).emit_dma_general(dg);
        }
    };

    if (use_pingpong) {
        // Double-buffered 512 KiB x 2 L2 SRAM ping-pong pipeline:
        // Overlaps DDR<->L2 GDMA staging/drain on slot ((k+1)&1) with CDMA C2C Send+RecvAdd on slot (k&1),
        // and replaces (n_chunks - 1) full 8-engine barriers with lightweight 4-core GDMA barriers.
        const uint16_t gdma_pre = kC2cGdmaBarrierBase;
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);

        // Prologue: stage chunk 0 into L2[0] and kick off CDMA chunk 0.
        // Use gdma_post (0x2B) here so consecutive 4-core GDMA barriers strictly alternate
        // 0x2B (prologue) -> 0x2A (k=0 stage) -> 0x2B (k=0 post) -> 0x2A (k=1 stage) -> ...
        // and never reuse the same hardware message counter back-to-back!
        emit_4core_stage(0u, kL2SramBaseAddr);
        cmd.emit_gdma_only_barrier(gdma_post);
        {
            const uint8_t ccl_pre0 = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre0, 2u);
            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_pre0, 2u);
            cdma.emit_tx_wait_msg(ccl_pre0, 2u);
            cdma.emit_nop();
        }

        for (uint32_t k = 0; k < n_chunks; ++k) {
            const uint32_t elem_off = k * kMaxChunkElems;
            const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
            const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kL2HalfBytes;
            const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((k + 1u) & 1u) * kL2HalfBytes;
            const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

            // CDMA runs chunk k on cur_l2
            CdmaSendDesc sd;
            sd.intr_en = 1;
            sd.stride_enable = 1;
            sd.nchw_copy = 1;
            sd.src_data_format = DmaFormat::Bf16;
            sd.psum_op = 1;
            sd.n_elems = chunk_elems;
            sd.src_addr = make_tagged_addr(ddr_tag, src_off + static_cast<uint64_t>(elem_off) * 2ULL);
            cdma.emit_send(sd);

            CdmaRecvDesc rd;
            rd.intr_en = 0;
            rd.stride_enable = 1;
            rd.nchw_copy = 0;
            rd.dst_data_format = DmaFormat::Bf16;
            rd.reduce_op = CdmaReduceOp::Add;
            rd.n_elems = chunk_elems;
            rd.dst_addr = cur_l2;
            cdma.emit_recv(rd);

            // Concurrently on all 4 GDMAs (using alt_l2, completely disjoint from cur_l2!):
            // 1) drain reduced chunk k-1 from alt_l2 -> DDR
            if (k > 0u) {
                emit_4core_drain(k - 1u, alt_l2);
            }
            // 2) stage next chunk k+1 from DDR -> alt_l2
            if (k + 1u < n_chunks) {
                const uint32_t next_elems = std::min(kMaxChunkElems, n_elems - (k + 1u) * kMaxChunkElems);
                if (k > 0u) {
                    const uint32_t prev_elems = std::min(kMaxChunkElems, n_elems - (k - 1u) * kMaxChunkElems);
                    if (next_elems != prev_elems) {
                        // Uneven tail slice changes per-core L2 offsets; drain all cores before overwriting alt_l2
                        // without reusing gdma_pre back-to-back.
                        cmd.emit_all_cores_barrier(next_barrier_msg());
                    }
                }
                emit_4core_stage(k + 1u, alt_l2);
                cmd.emit_gdma_only_barrier(gdma_pre);
            }

            // Wait for CDMA chunk k to finish reducing into cur_l2
            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_post, 2u);
            cdma.emit_tx_wait_msg(ccl_post, 2u);
            cdma.emit_nop();
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

            ++c2c_seq;

            // Immediately kick off CDMA chunk k+1 on alt_l2 (already staged & barriered!)
            if (k + 1u < n_chunks) {
                const uint8_t next_ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
                cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(next_ccl_pre, 2u);
                cdma.emit_nop();
                cdma.emit_tx_send_msg(next_ccl_pre, 2u);
                cdma.emit_tx_wait_msg(next_ccl_pre, 2u);
                cdma.emit_nop();
            }

            // Confirm to all 4 GDMAs that cur_l2 is ready to drain
            cmd.emit_gdma_only_barrier(gdma_post);
        }

        // Epilogue: drain final chunk (n_chunks - 1) from L2 -> DDR and full 8-engine barrier
        const uint64_t last_l2 = kL2SramBaseAddr + static_cast<uint64_t>((n_chunks - 1u) & 1u) * kL2HalfBytes;
        emit_4core_drain(n_chunks - 1u, last_l2);
        cmd.emit_all_cores_barrier(next_barrier_msg());
        return;
    }

    for (uint32_t elem_off = 0; elem_off < n_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
        const bool single_core_copy = (chunk_elems <= kSingleCoreCopyMaxElems);
        const uint16_t gdma_pre = kC2cGdmaBarrierBase;
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        // 1. DDR -> L2 SRAM staging via DMA_general (single Core 3 for <= 8 KiB, parallel 4-core for larger).
        if (single_core_copy) {
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = chunk_elems;
            dg.src_addr = make_tagged_addr(ddr_tag, src_off + static_cast<uint64_t>(elem_off) * 2ULL);
            dg.dst_addr = kL2SramBaseAddr;
            cmd.core(kCoreNum - 1u).emit_dma_general(dg);
        } else {
            const uint32_t q = chunk_elems / kCoreNum;
            const uint32_t rem = chunk_elems % kCoreNum;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                const uint32_t cnt = q + (c < rem ? 1u : 0u);
                if (cnt == 0u) continue;
                const uint32_t local_elem = c * q + std::min(c, rem);
                const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
                const uint64_t ddr_byte = src_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = cnt;
                dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte);
                dg.dst_addr = kL2SramBaseAddr + local_byte;
                cmd.core(c).emit_dma_general(dg);
            }
            // 2. All 4 GDMAs confirm L2 SRAM staging is complete (cnt = 4).
            cmd.emit_gdma_only_barrier(gdma_pre);
        }

        // 3. Core 3 GDMA <-> CDMA pre-handshake (cnt = 2).
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        // 4. Hardware C2C exchange + in-flight BF16 ADD reduction into L2 SRAM.
        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 1;
        sd.n_elems = chunk_elems;
        sd.src_addr = make_tagged_addr(ddr_tag, src_off + static_cast<uint64_t>(elem_off) * 2ULL);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Add;
        rd.n_elems = chunk_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        // 5. CDMA <-> Core 3 GDMA post-handshake (cnt = 2).
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

        // 6-7. L2 SRAM -> DDR write-back via DMA_general.
        if (single_core_copy) {
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = chunk_elems;
            dg.src_addr = kL2SramBaseAddr;
            dg.dst_addr = make_tagged_addr(ddr_tag, dst_off + static_cast<uint64_t>(elem_off) * 2ULL);
            cmd.core(kCoreNum - 1u).emit_dma_general(dg);
        } else {
            // All 4 GDMAs confirm hardware reduction finished (cnt = 4).
            cmd.emit_gdma_only_barrier(gdma_post);
            const uint32_t q = chunk_elems / kCoreNum;
            const uint32_t rem = chunk_elems % kCoreNum;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                const uint32_t cnt = q + (c < rem ? 1u : 0u);
                if (cnt == 0u) continue;
                const uint32_t local_elem = c * q + std::min(c, rem);
                const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
                const uint64_t ddr_byte = dst_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = cnt;
                dg.src_addr = kL2SramBaseAddr + local_byte;
                dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte);
                cmd.core(c).emit_dma_general(dg);
            }
        }

        // 8. Full 8-engine barrier: guarantees L2 SRAM is drained before the next chunk
        //    (when tiling > 512 KiB) and guarantees all cores' BDC+GDMA observe reduced DDR.
        cmd.emit_all_cores_barrier(next_barrier_msg());
        ++c2c_seq;
    }
}

void emit_c2c_broadcast_2chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              uint8_t ddr_tag,
                              uint64_t off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier) {
    if (n_bytes == 0u) return;
    if ((n_bytes & 1u) != 0u) {
        throw std::invalid_argument("emit_c2c_broadcast_2chip requires even n_bytes");
    }
    if (rank > 1u) {
        throw std::invalid_argument("emit_c2c_broadcast_2chip requires rank in {0, 1}");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_broadcast_2chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_broadcast_2chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 x 2B = 512 KiB
    constexpr uint32_t kSingleCoreCopyMaxElems = 8192u; // <= 16 KiB via Core 3 alone (zero GDMA-only barriers)
    const uint32_t total_elems = n_bytes / 2u;

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(msg++);
    }

    auto& cdma = cmd.cdma();
    for (uint32_t elem_off = 0; elem_off < total_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
        const bool single_core_copy = (chunk_elems <= kSingleCoreCopyMaxElems);
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        // 1. Core 3 GDMA <-> CDMA pre-handshake (cnt = 2).
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        // 2. Bit-exact C2C Nop transfer (Rank 0 DDR -> Rank 1 L2 SRAM; Rank 0 ignores received L2 data).
        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 0;
        sd.n_elems = chunk_elems;
        sd.src_addr = make_tagged_addr(ddr_tag, off + static_cast<uint64_t>(elem_off) * 2ULL);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Nop;
        rd.n_elems = chunk_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        // 3. CDMA <-> Core 3 GDMA post-handshake (cnt = 2).
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

        // 4. Rank 1 writes L2 SRAM -> DDR (Rank 0 already holds the exact source buffer in DDR).
        if (rank == 1u) {
            if (single_core_copy) {
                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = chunk_elems;
                dg.src_addr = kL2SramBaseAddr;
                dg.dst_addr = make_tagged_addr(ddr_tag, off + static_cast<uint64_t>(elem_off) * 2ULL);
                cmd.core(kCoreNum - 1u).emit_dma_general(dg);
            } else {
                cmd.emit_gdma_only_barrier(gdma_post);
                const uint32_t q = chunk_elems / kCoreNum;
                const uint32_t rem = chunk_elems % kCoreNum;
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    const uint32_t cnt = q + (c < rem ? 1u : 0u);
                    if (cnt == 0u) continue;
                    const uint32_t local_elem = c * q + std::min(c, rem);
                    DmaGeneralDesc dg;
                    dg.src_data_format = DmaFormat::Bf16;
                    dg.src_wsize = cnt;
                    dg.src_addr = kL2SramBaseAddr + static_cast<uint64_t>(local_elem) * 2ULL;
                    dg.dst_addr = make_tagged_addr(ddr_tag, off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL);
                    cmd.core(c).emit_dma_general(dg);
                }
            }
        }

        cmd.emit_all_cores_barrier(msg++);
        ++c2c_seq;
    }
}

void emit_c2c_send_recv_2chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              uint8_t src_tag,
                              uint64_t src_off,
                              uint8_t dst_tag,
                              uint64_t dst_off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier) {
    if (n_bytes == 0u) return;
    if ((n_bytes & 1u) != 0u) {
        throw std::invalid_argument("emit_c2c_send_recv_2chip requires even n_bytes");
    }
    if (rank > 1u) {
        throw std::invalid_argument("emit_c2c_send_recv_2chip requires rank in {0, 1}");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_send_recv_2chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (src_tag < kTagCoeff || src_tag > kTagUserEnd || dst_tag < kTagCoeff || dst_tag > kTagUserEnd) {
        throw std::invalid_argument("emit_c2c_send_recv_2chip invalid DDR tag");
    }

    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 512 KiB BF16
    constexpr uint64_t kL2HalfBytes = kL2SramSizeBytes / 2u;
    constexpr uint32_t kSingleCoreCopyMaxElems = 8192u; // <= 16 KiB via Core 3 alone
    const uint32_t total_elems = n_bytes / 2u;

    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    const uint32_t n_chunks = div_up(total_elems, kMaxChunkElems);
    const char* no_pp = std::getenv("CV84X6_NO_C2C_PINGPONG");
    const bool use_pingpong = (n_chunks >= 2u) && (!no_pp || no_pp[0] == '\0' || no_pp[0] == '0');

    auto emit_4core_drain = [&](uint32_t chunk_idx, uint64_t l2_addr) {
        const uint32_t elem_off = chunk_idx * kMaxChunkElems;
        const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
        const uint32_t q = chunk_elems / kCoreNum;
        const uint32_t rem = chunk_elems % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t cnt = q + (c < rem ? 1u : 0u);
            if (cnt == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = l2_addr + static_cast<uint64_t>(local_elem) * 2ULL;
            dg.dst_addr = make_tagged_addr(dst_tag, dst_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL);
            cmd.core(c).emit_dma_general(dg);
        }
    };

    const uint8_t tx_tag = (rank == 0u) ? src_tag : dst_tag;
    const uint64_t tx_base = (rank == 0u) ? src_off : dst_off;

    if (use_pingpong) {
        // Double-buffered 512 KiB x 2 L2 SRAM ping-pong unidirectional transfer:
        // Rank 1 overlaps L2->DDR drain of chunk (k-1) on alt_l2 with CDMA Recv of chunk k on cur_l2.
        // Strictly alternates GDMA-only barrier IDs (0x2A / 0x2B) across consecutive chunks.
        const uint16_t gdma_bar[2] = {
            kC2cGdmaBarrierBase,
            static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u),
        };
        uint32_t gdma_bar_parity = 0u;
        {
            const uint8_t ccl_pre0 = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre0, 2u);
            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_pre0, 2u);
            cdma.emit_tx_wait_msg(ccl_pre0, 2u);
            cdma.emit_nop();
        }
        for (uint32_t k = 0; k < n_chunks; ++k) {
            const uint32_t elem_off = k * kMaxChunkElems;
            const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
            const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kL2HalfBytes;
            const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((k + 1u) & 1u) * kL2HalfBytes;
            const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

            CdmaSendDesc sd;
            sd.intr_en = 1;
            sd.stride_enable = 1;
            sd.nchw_copy = 1;
            sd.src_data_format = DmaFormat::Bf16;
            sd.psum_op = 0;
            sd.n_elems = chunk_elems;
            sd.src_addr = make_tagged_addr(tx_tag, tx_base + static_cast<uint64_t>(elem_off) * 2ULL);
            cdma.emit_send(sd);

            CdmaRecvDesc rd;
            rd.intr_en = 0;
            rd.stride_enable = 1;
            rd.nchw_copy = 0;
            rd.dst_data_format = DmaFormat::Bf16;
            rd.reduce_op = CdmaReduceOp::Nop;
            rd.n_elems = chunk_elems;
            rd.dst_addr = cur_l2;
            cdma.emit_recv(rd);

            // Rank 1 concurrently drains chunk k-1 from alt_l2 -> DDR while CDMA fills cur_l2.
            if (rank == 1u && k > 0u) {
                emit_4core_drain(k - 1u, alt_l2);
                if (k + 1u < n_chunks) {
                    // Ensure alt_l2 drain completes before CDMA reuses alt_l2 on chunk k+1.
                    cmd.emit_gdma_only_barrier(gdma_bar[gdma_bar_parity & 1u]);
                    ++gdma_bar_parity;
                }
            }

            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_post, 2u);
            cdma.emit_tx_wait_msg(ccl_post, 2u);
            cdma.emit_nop();
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

            ++c2c_seq;

            if (k + 1u < n_chunks) {
                const uint8_t next_ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
                cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(next_ccl_pre, 2u);
                cdma.emit_nop();
                cdma.emit_tx_send_msg(next_ccl_pre, 2u);
                cdma.emit_tx_wait_msg(next_ccl_pre, 2u);
                cdma.emit_nop();
            }

            if (rank == 1u) {
                cmd.emit_gdma_only_barrier(gdma_bar[gdma_bar_parity & 1u]);
                ++gdma_bar_parity;
            }
        }
        if (rank == 1u) {
            const uint64_t last_l2 = kL2SramBaseAddr + static_cast<uint64_t>((n_chunks - 1u) & 1u) * kL2HalfBytes;
            emit_4core_drain(n_chunks - 1u, last_l2);
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
        return;
    }

    for (uint32_t elem_off = 0; elem_off < total_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
        const bool single_core_copy = (chunk_elems <= kSingleCoreCopyMaxElems);
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 0;
        sd.n_elems = chunk_elems;
        sd.src_addr = make_tagged_addr(tx_tag, tx_base + static_cast<uint64_t>(elem_off) * 2ULL);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Nop;
        rd.n_elems = chunk_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

        if (rank == 1u) {
            if (single_core_copy) {
                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = chunk_elems;
                dg.src_addr = kL2SramBaseAddr;
                dg.dst_addr = make_tagged_addr(dst_tag, dst_off + static_cast<uint64_t>(elem_off) * 2ULL);
                cmd.core(kCoreNum - 1u).emit_dma_general(dg);
            } else {
                cmd.emit_gdma_only_barrier(gdma_post);
                emit_4core_drain(elem_off / kMaxChunkElems, kL2SramBaseAddr);
            }
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
        ++c2c_seq;
    }
}

void emit_c2c_exchange_halves_f32_2chip(MultiCoreCmdBuffer& cmd,
                                        uint32_t rank,
                                        uint8_t ddr_tag,
                                        uint64_t base_off,
                                        uint32_t half_elems,
                                        uint16_t& msg,
                                        uint32_t& c2c_seq,
                                        bool skip_start_barrier) {
    if (half_elems == 0u) return;
    if (rank > 1u) {
        throw std::invalid_argument("emit_c2c_exchange_halves_f32_2chip requires rank in {0, 1}");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_exchange_halves_f32_2chip requires 4-core full-chip topology");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_exchange_halves_f32_2chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    const uint64_t half_bytes = static_cast<uint64_t>(half_elems) * sizeof(float);
    if (half_bytes > kL2SramSizeBytes / 2u) {
        throw std::invalid_argument("emit_c2c_exchange_halves_f32_2chip exceeds single L2 SRAM tile");
    }
    const uint32_t n_u16 = half_elems * 2u;
    const uint64_t send_off = base_off + (rank == 0u ? 0ULL : half_bytes);
    const uint64_t recv_off = base_off + (rank == 0u ? half_bytes : 0ULL);

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(msg++);
    }

    const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
    const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);
    auto& cdma = cmd.cdma();

    cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
    cdma.emit_nop();
    cdma.emit_tx_send_msg(ccl_pre, 2u);
    cdma.emit_tx_wait_msg(ccl_pre, 2u);
    cdma.emit_nop();

    CdmaSendDesc sd;
    sd.intr_en = 1;
    sd.stride_enable = 1;
    sd.nchw_copy = 1;
    sd.src_data_format = DmaFormat::Bf16;
    sd.psum_op = 0;
    sd.n_elems = n_u16;
    sd.src_addr = make_tagged_addr(ddr_tag, send_off);
    cdma.emit_send(sd);

    CdmaRecvDesc rd;
    rd.intr_en = 0;
    rd.stride_enable = 1;
    rd.nchw_copy = 0;
    rd.dst_data_format = DmaFormat::Bf16;
    rd.reduce_op = CdmaReduceOp::Nop;
    rd.n_elems = n_u16;
    rd.dst_addr = kL2SramBaseAddr;
    cdma.emit_recv(rd);

    cdma.emit_nop();
    cdma.emit_tx_send_msg(ccl_post, 2u);
    cdma.emit_tx_wait_msg(ccl_post, 2u);
    cdma.emit_nop();
    cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

    DmaGeneralDesc dg;
    dg.src_data_format = DmaFormat::Bf16;
    dg.src_wsize = n_u16;
    dg.src_addr = kL2SramBaseAddr;
    dg.dst_addr = make_tagged_addr(ddr_tag, recv_off);
    cmd.core(kCoreNum - 1u).emit_dma_general(dg);

    cmd.emit_all_cores_barrier(msg++);
    ++c2c_seq;
}

C2cPrefillChunkPolicy resolve_c2c_prefill_chunk_policy(uint32_t M,
                                                       size_t n_layers,
                                                       int env_chunk_layers) {
    C2cPrefillChunkPolicy policy;
    if (M <= kC2cPrefillDecodeThresholdM || n_layers <= 1u) {
        // Decode (M <= 8) must remain 100% single-launch fused all-layers (zero extra launch tax).
        policy.enabled = false;
        policy.max_layers_per_seg = 0u;
        return policy;
    }
    policy.enabled = true;
    const uint32_t layers_u32 = static_cast<uint32_t>(
        std::min<size_t>(n_layers, static_cast<size_t>(UINT32_MAX)));
    if (env_chunk_layers > 0) {
        policy.max_layers_per_seg = std::min<uint32_t>(
            static_cast<uint32_t>(env_chunk_layers), layers_u32);
    } else {
        policy.max_layers_per_seg = std::min<uint32_t>(
            kDefaultC2cPrefillChunkLayers, layers_u32);
    }
    policy.max_cmds_per_core = kDefaultC2cPrefillMaxCmdsPerCore;
    policy.max_cdma_cmds = kDefaultC2cPrefillMaxCdmaCmds;
    return policy;
}

bool should_flush_c2c_prefill_segment(const MultiCoreCmdBuffer& cmd,
                                      uint32_t seg_layers,
                                      const C2cPrefillChunkPolicy& policy) {
    if (!policy.enabled || seg_layers == 0u) return false;
    if (policy.max_layers_per_seg > 0u && seg_layers >= policy.max_layers_per_seg) {
        return true;
    }
    if (policy.max_cdma_cmds > 0u && cmd.cdma().cmd_count() >= policy.max_cdma_cmds) {
        return true;
    }
    if (policy.max_cmds_per_core > 0u) {
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            if (cmd.core(c).bdc_cmd_count() >= policy.max_cmds_per_core ||
                cmd.core(c).gdma_cmd_count() >= policy.max_cmds_per_core) {
                return true;
            }
        }
    }
    return false;
}

uint32_t choose_c2c_prefill_token_cap(uint32_t M,
                                      uint32_t streams,
                                      size_t n_layers,
                                      int env_cap) {
    if (M == 0u) return 0u;
    const uint32_t s = std::max<uint32_t>(1u, streams);
    uint32_t cap = 512u;
    if (env_cap >= 32) {
        cap = static_cast<uint32_t>(std::clamp(env_cap, 32, 512));
    } else if (s > 1u && n_layers >= kC2cDeepModelMinLayers) {
        // Multi-stream deep Prefill: narrow block cap to <= 256 tokens to halve L2 SRAM
        // AllReduce tiling rounds and neuron_ion peak footprint while keeping streams == 1 at 512.
        cap = 256u;
    }
    uint32_t bounded = std::min<uint32_t>(M, cap);
    if (s > 1u) {
        const uint32_t tps = std::max<uint32_t>(1u, bounded / s);
        bounded = std::min<uint32_t>(M, tps * s);
    }
    return std::max<uint32_t>(1u, bounded);
}

void emit_c2c_allreduce_4chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              C2cAllReduceAlgo algo,
                              uint8_t ddr_tag,
                              uint64_t src_off,
                              uint64_t dst_off,
                              uint32_t n_elems,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier) {
    if (n_elems == 0u) return;
    if (rank >= 4u) {
        throw std::invalid_argument("emit_c2c_allreduce_4chip requires rank in [0..3]");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_4chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_4chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 BF16 = 512 KiB
    constexpr uint32_t kSingleCoreCopyMaxElems = 4096u;
    const uint16_t gdma_pre = kC2cGdmaBarrierBase;
    const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);

    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto emit_ddr_to_l2 = [&](uint64_t ddr_byte_off, uint32_t cnt) {
        if (cnt <= kSingleCoreCopyMaxElems) {
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte_off);
            dg.dst_addr = kL2SramBaseAddr;
            cmd.core(kCoreNum - 1u).emit_dma_general(dg);
        } else {
            const uint32_t q = cnt / kCoreNum;
            const uint32_t rem = cnt % kCoreNum;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                const uint32_t lc = q + (c < rem ? 1u : 0u);
                if (lc == 0u) continue;
                const uint32_t local_elem = c * q + std::min(c, rem);
                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = lc;
                dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte_off + static_cast<uint64_t>(local_elem) * 2ULL);
                dg.dst_addr = kL2SramBaseAddr + static_cast<uint64_t>(local_elem) * 2ULL;
                cmd.core(c).emit_dma_general(dg);
            }
            cmd.emit_gdma_only_barrier(gdma_pre);
        }
    };

    auto emit_l2_to_ddr = [&](uint64_t ddr_byte_off, uint32_t cnt) {
        if (cnt <= kSingleCoreCopyMaxElems) {
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = kL2SramBaseAddr;
            dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte_off);
            cmd.core(kCoreNum - 1u).emit_dma_general(dg);
        } else {
            cmd.emit_gdma_only_barrier(gdma_post);
            const uint32_t q = cnt / kCoreNum;
            const uint32_t rem = cnt % kCoreNum;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                const uint32_t lc = q + (c < rem ? 1u : 0u);
                if (lc == 0u) continue;
                const uint32_t local_elem = c * q + std::min(c, rem);
                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = lc;
                dg.src_addr = kL2SramBaseAddr + static_cast<uint64_t>(local_elem) * 2ULL;
                dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte_off + static_cast<uint64_t>(local_elem) * 2ULL);
                cmd.core(c).emit_dma_general(dg);
            }
        }
    };

    // If out-of-place, copy src_off -> dst_off once via L2 SRAM so all multi-step exchanges operate in-place on dst_off.
    if (src_off != dst_off) {
        for (uint32_t elem_off = 0; elem_off < n_elems; elem_off += kMaxChunkElems) {
            const uint32_t chunk = std::min(kMaxChunkElems, n_elems - elem_off);
            emit_ddr_to_l2(src_off + static_cast<uint64_t>(elem_off) * 2ULL, chunk);
            emit_l2_to_ddr(dst_off + static_cast<uint64_t>(elem_off) * 2ULL, chunk);
            cmd.emit_all_cores_barrier(next_barrier_msg());
        }
    }

    auto& cdma = cmd.cdma();
    auto emit_cdma_round = [&](uint64_t send_ddr_off, uint32_t send_elems, uint8_t psum_op,
                               uint64_t recv_ddr_off, uint32_t recv_elems,
                               bool stage_local_l2, CdmaReduceOp reduce_op, bool drain_l2) {
        if (stage_local_l2) {
            emit_ddr_to_l2(recv_ddr_off, recv_elems);
        }
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = psum_op;
        sd.n_elems = send_elems;
        sd.src_addr = make_tagged_addr(ddr_tag, send_ddr_off);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = reduce_op;
        rd.n_elems = recv_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

        if (drain_l2) {
            emit_l2_to_ddr(recv_ddr_off, recv_elems);
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
        ++c2c_seq;
    };

    // Use Cascade 3-stage Meet-in-the-Middle when explicitly requested OR for tiny n_elems < 4.
    if (algo == C2cAllReduceAlgo::Cascade || n_elems < 4u) {
        for (uint32_t elem_off = 0; elem_off < n_elems; elem_off += kMaxChunkElems) {
            const uint32_t chunk = std::min(kMaxChunkElems, n_elems - elem_off);
            const uint64_t off_b = dst_off + static_cast<uint64_t>(elem_off) * 2ULL;

            // Stage 0 (Edge -> Inner): 0 -> 1 (Rank 1 Add: x0+x1) and 3 -> 2 (Rank 2 Add: x3+x2)
            const bool is_inner = (rank == 1u || rank == 2u);
            emit_cdma_round(off_b, chunk, is_inner ? 0u : 1u,
                            off_b, chunk,
                            /*stage_local_l2=*/is_inner,
                            is_inner ? CdmaReduceOp::Add : CdmaReduceOp::Nop,
                            /*drain_l2=*/is_inner);

            // Stage 1 (Inner <-> Inner): 1 <-> 2 bidirectional Add -> S = (x0+x1) + (x2+x3)
            if (is_inner) {
                emit_cdma_round(off_b, chunk, 1u,
                                off_b, chunk,
                                /*stage_local_l2=*/true,
                                CdmaReduceOp::Add,
                                /*drain_l2=*/true);
            }

            // Stage 2 (Inner -> Edge): 1 -> 0 (Nop) and 2 -> 3 (Nop)
            emit_cdma_round(off_b, chunk, 0u,
                            off_b, chunk,
                            /*stage_local_l2=*/false,
                            CdmaReduceOp::Nop,
                            /*drain_l2=*/!is_inner);
        }
        return;
    }

    // Ring mode (4-chip PCIe Switch / Ring): 3-step Reduce-Scatter + 3-step AllGather.
    // Every step transmits slice s along 1-hop clockwise edge rank -> (rank + 1) % 4.
    std::array<uint32_t, 4> slice_off{};
    std::array<uint32_t, 4> slice_cnt{};
    const uint32_t q4 = n_elems / 4u;
    const uint32_t r4 = n_elems % 4u;
    for (uint32_t s = 0; s < 4u; ++s) {
        slice_cnt[s] = q4 + (s < r4 ? 1u : 0u);
        slice_off[s] = s * q4 + std::min(s, r4);
    }

    // Phase 1: 3 Reduce-Scatter steps
    for (uint32_t step = 0; step < 3u; ++step) {
        const uint32_t send_s = (rank + 4u - step) & 3u;
        const uint32_t recv_s = (rank + 3u - step) & 3u;
        const uint32_t send_total = slice_cnt[send_s];
        const uint32_t recv_total = slice_cnt[recv_s];
        const uint32_t max_total = std::max(send_total, recv_total);
        const uint32_t n_tiles = div_up(max_total, kMaxChunkElems);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            const uint32_t t_off = t * kMaxChunkElems;
            const uint32_t s_cnt = (t_off < send_total) ? std::min(kMaxChunkElems, send_total - t_off) : 0u;
            const uint32_t r_cnt = (t_off < recv_total) ? std::min(kMaxChunkElems, recv_total - t_off) : 0u;
            const uint64_t s_addr = dst_off + static_cast<uint64_t>(slice_off[send_s] + t_off) * 2ULL;
            const uint64_t r_addr = dst_off + static_cast<uint64_t>(slice_off[recv_s] + t_off) * 2ULL;
            emit_cdma_round(s_addr, s_cnt, 1u,
                            r_addr, r_cnt,
                            /*stage_local_l2=*/(r_cnt > 0u),
                            CdmaReduceOp::Add,
                            /*drain_l2=*/(r_cnt > 0u));
        }
    }

    // Phase 2: 3 AllGather steps
    for (uint32_t step = 0; step < 3u; ++step) {
        const uint32_t send_s = (rank + 5u - step) & 3u;
        const uint32_t recv_s = (rank + 4u - step) & 3u;
        const uint32_t send_total = slice_cnt[send_s];
        const uint32_t recv_total = slice_cnt[recv_s];
        const uint32_t max_total = std::max(send_total, recv_total);
        const uint32_t n_tiles = div_up(max_total, kMaxChunkElems);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            const uint32_t t_off = t * kMaxChunkElems;
            const uint32_t s_cnt = (t_off < send_total) ? std::min(kMaxChunkElems, send_total - t_off) : 0u;
            const uint32_t r_cnt = (t_off < recv_total) ? std::min(kMaxChunkElems, recv_total - t_off) : 0u;
            const uint64_t s_addr = dst_off + static_cast<uint64_t>(slice_off[send_s] + t_off) * 2ULL;
            const uint64_t r_addr = dst_off + static_cast<uint64_t>(slice_off[recv_s] + t_off) * 2ULL;
            emit_cdma_round(s_addr, s_cnt, 0u,
                            r_addr, r_cnt,
                            /*stage_local_l2=*/false,
                            CdmaReduceOp::Nop,
                            /*drain_l2=*/(r_cnt > 0u));
        }
    }
}

void emit_c2c_allreduce_bf16_nchip(MultiCoreCmdBuffer& cmd,
                                   size_t n_ranks,
                                   uint32_t rank,
                                   C2cTopologyKind topo_kind,
                                   uint8_t ddr_tag,
                                   uint64_t src_off,
                                   uint64_t dst_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq,
                                   bool skip_start_barrier) {
    if (n_ranks == 2u) {
        emit_c2c_allreduce_bf16_2chip(cmd, ddr_tag, src_off, dst_off, n_elems,
                                      msg, c2c_seq, skip_start_barrier);
        return;
    }
    if (n_ranks == 4u) {
        const C2cAllReduceAlgo algo = (topo_kind == C2cTopologyKind::QuadCascade)
                                          ? C2cAllReduceAlgo::Cascade
                                          : C2cAllReduceAlgo::Ring;
        emit_c2c_allreduce_4chip(cmd, rank, algo, ddr_tag, src_off, dst_off, n_elems,
                                 msg, c2c_seq, skip_start_barrier);
        return;
    }
    throw std::invalid_argument("emit_c2c_allreduce_bf16_nchip unsupported n_ranks: " +
                                std::to_string(n_ranks));
}

} // namespace cv84x6
