#include "sim_executor.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>

using namespace cv84x6;
using namespace cv84x6::sim;

namespace {

// Walk the input bits of each encoder, keeping its opcode fixed. This also
// covers split fields, signed operands and fields repeated on the wire.
template<class D, class Decoded, class End>
void check_descriptor(D Decoded::*field, uint8_t D::*opcode, const End& end) {
    static_assert(std::is_trivially_copyable_v<D>);
    static_assert(D::kSize + End::kSize <= kCmdAlignBytes);
    std::array<uint8_t, kCmdAlignBytes> stream{};
    const auto terminator = end.encode();
    std::copy(terminator.begin(), terminator.end(), stream.begin() + D::kSize);
    std::vector<Decoded> decoded;
    for (size_t bit = 0; bit <= sizeof(D) * 8u; ++bit) {
        // The descriptors contain only integers and fixed-underlying-type enums.
        std::array<uint8_t, sizeof(D)> bits{};
        if (bit == sizeof(D) * 8u) bits.fill(0xff);
        else bits[bit / 8u] = 1u << (bit % 8u);
        D d{};
        std::memcpy(static_cast<void*>(&d), bits.data(), sizeof(d));
        d.*opcode = D{}.*opcode;
        const auto bytes = d.encode();
        std::copy(bytes.begin(), bytes.end(), stream.begin());
        if constexpr (std::is_same_v<Decoded, SimDecodedBdc>) {
            ASSERT_TRUE(decode_sim_bdc_stream(stream.data(), stream.size(), decoded));
        } else if constexpr (std::is_same_v<Decoded, SimDecodedGdma>) {
            ASSERT_TRUE(decode_sim_gdma_stream(stream.data(), stream.size(), decoded));
        } else {
            ASSERT_TRUE(decode_sim_cdma_stream(stream.data(), stream.size(), 0, decoded));
        }
        ASSERT_TRUE(!decoded.empty());
        ASSERT_EQ(decoded.front().byte_size, D::kSize);
        ASSERT_TRUE((decoded.front().*field).encode() == bytes);
    }
}

TEST_CASE(isa_all_descriptor_bitfields_round_trip) {
    const auto tiu = TiuSysDesc::end(0);
    check_descriptor(&SimDecodedBdc::ar, &ArDesc::tsk_typ, tiu);
    check_descriptor(&SimDecodedBdc::mm2, &Mm2Desc::tsk_typ, tiu);
    check_descriptor(&SimDecodedBdc::rq_dq, &RqDqDesc::tsk_typ, tiu);
    check_descriptor(&SimDecodedBdc::cw_bc, &CwBcDesc::tsk_typ, tiu);
    check_descriptor(&SimDecodedBdc::sfu, &SfuDesc::tsk_typ, tiu);
    check_descriptor(&SimDecodedBdc::reduce, &ReduceDesc::tsk_typ, tiu);
    check_descriptor(&SimDecodedBdc::cmp, &CmpDesc::tsk_typ, tiu);
    check_descriptor(&SimDecodedBdc::sys, &TiuSysDesc::tsk_typ, tiu);
    const auto dma = DmaSysDesc::chain_end(0);
    check_descriptor(&SimDecodedGdma::tensor, &DmaTensorDesc::cmd_type, dma);
    check_descriptor(&SimDecodedGdma::matrix, &DmaMatrixDesc::cmd_type, dma);
    check_descriptor(&SimDecodedGdma::general, &DmaGeneralDesc::cmd_type, dma);
    check_descriptor(&SimDecodedGdma::gather, &DmaGatherDesc::cmd_type, dma);
    check_descriptor(&SimDecodedGdma::sys, &DmaSysDesc::cmd_type, dma);
    const auto cdma = CdmaSysDesc::chain_end();
    check_descriptor(&SimDecodedCdma::send, &CdmaSendDesc::cmd_type, cdma);
    check_descriptor(&SimDecodedCdma::recv, &CdmaRecvDesc::cmd_type, cdma);
    check_descriptor(&SimDecodedCdma::sys, &CdmaSysDesc::cmd_type, cdma);
}

TEST_CASE(isa_cdma_count_bounds_include_chain_end) {
    CdmaCmdStream cmds;
    cmds.emit_nop();
    cmds.finalize();
    std::vector<SimDecodedCdma> out;
    ASSERT_TRUE(decode_sim_cdma_stream(cmds.data(), cmds.size(), cmds.cmd_count(), out));
    ASSERT_EQ(out.size(), 2u);
    ASSERT_TRUE(!decode_sim_cdma_stream(cmds.data(), cmds.size(), 1u, out));
    ASSERT_TRUE(!decode_sim_cdma_stream(cmds.data(), cmds.size(), 3u, out));
    ASSERT_TRUE(!decode_sim_cdma_stream(cmds.data(), cmds.size(), UINT32_MAX, out));
    ASSERT_TRUE(!decode_sim_cdma_stream(cmds.data(), 31u, 0, out));
}

struct Fixture {
    VirtualIonPool ion{build_topology_config(SimTopoKind::SingleSoc).devices.front()};
    SimStreamCache cache;
    SimIsaExecutor executor{SimExecMode::FullCpu, true, nullptr, nullptr};

    uint64_t upload(size_t bytes, const void* data = nullptr) {
        uint64_t addr = 0;
        uint32_t heap = 0;
        ASSERT_TRUE(ion.alloc(bytes, 1, addr, heap));
        if (data) ASSERT_TRUE(ion.write(addr, data, bytes));
        return addr;
    }

    MultiFullnetRequest build(MultiCoreCmdBuffer& cmd) {
        cmd.finalize();
        MultiFullnetRequest req;
        req.num_cores = cmd.num_cores();
        for (uint32_t i = 0; i < req.num_cores; ++i) {
            const auto& c = cmd.core(i);
            req.bdc_cmd_addrs[i] = upload(c.bdc_size(), c.bdc_data());
            req.gdma_cmd_addrs[i] = upload(c.gdma_size(), c.gdma_data());
            req.cmd_groups[i].push_back({static_cast<int32_t>(c.bdc_cmd_count()),
                                         static_cast<int32_t>(c.gdma_cmd_count()),
                                         static_cast<uint32_t>(c.bdc_size()),
                                         static_cast<uint32_t>(c.gdma_size())});
        }
        return req;
    }

    SimExecResult run(const MultiFullnetRequest& req) {
        return executor.execute_single_chip(0, ion, cache, req);
    }
};

TEST_CASE(isa_wire_rejects_inconsistent_cores_and_ports) {
    Fixture f;
    MultiCoreCmdBuffer cmd(2, 0);
    auto req = f.build(cmd);
    req.inputs.push_back({f.upload(64), make_tagged_addr(4, 0), 64});
    req.sccl = {2, 0, 0, 0};
    req.cdma_cmd_nums[0] = 1;
    req.cdma_cmd_addrs[0] = f.upload(128);
    auto wire = build_multi_fullnet_payload(req);
    MultiFullnetRequest decoded;
    auto decode = [&]() { return deserialize_multi_fullnet_payload(wire.data(), wire.size(), 2, decoded); };
    ASSERT_TRUE(decode());
    const size_t core = wire.size() / 2;
    for (size_t offset : {core + 4, core - 28, core * 2 - 44, core * 2 - 28, core * 2 - 20}) {
        wire[offset] ^= 1;
        ASSERT_TRUE(!decode());
        wire[offset] ^= 1;
    }
    req.cmd_groups[0][0].bdc_cmd_num = -1;
    wire = build_multi_fullnet_payload(req);
    ASSERT_TRUE(!decode());
    req.cmd_groups[1].clear();
    ASSERT_TRUE(!f.run(req).ok);
    ASSERT_TRUE(!f.executor.execute_multi_chip_sccl({0, 1}, {&f.ion, nullptr}, {&f.cache, nullptr}, {req, req}).ok);
}

TEST_CASE(isa_stream_cache_tracks_successful_versions_per_stream) {
    Fixture f;
    const auto end = TiuSysDesc::end(0).encode();
    auto addr = f.upload(256);
    std::string error;
    bool dynamic = true;
    auto get = [&](uint64_t offset) {
        return f.cache.get_or_decode_bdc(f.ion, addr + offset, 128, error, &dynamic);
    };
    ASSERT_TRUE(f.ion.write(addr, end.data(), end.size()));
    ASSERT_TRUE(f.ion.write(addr + 128, end.data(), end.size()));
    const auto first = get(0);
    ASSERT_TRUE(first && !dynamic);
    ASSERT_TRUE(get(128) && !dynamic);
    ASSERT_TRUE(get(0) == first && !dynamic);
    ASSERT_TRUE(f.ion.memset_dev(addr, 0, end.size()));
    ASSERT_TRUE(!get(0) && !dynamic);
    ASSERT_TRUE(f.ion.write(addr, end.data(), end.size()));
    ASSERT_TRUE(get(0) != first && dynamic);
    ASSERT_TRUE(get(128) && dynamic);
    ASSERT_TRUE(f.ion.free(addr));
    ASSERT_EQ(f.upload(256), addr);
    ASSERT_TRUE(f.ion.write(addr, end.data(), end.size()));
    ASSERT_TRUE(get(0) && !dynamic);
    uint8_t* data = nullptr;
    ASSERT_TRUE(f.ion.resolve(addr, end.size(), true, data, nullptr, error));
    std::memset(data, 0, end.size());
    ASSERT_TRUE(!get(0));
}

TEST_CASE(isa_unsatisfiable_multicore_wait_fails_and_recovers) {
    Fixture f;
    MultiCoreCmdBuffer cmd(4, 0);
    cmd.core(0).emit_tiu_sys(TiuSysDesc::wait_msg(5, 1, 0));
    auto failed = f.run(f.build(cmd));
    ASSERT_TRUE(!failed.ok && failed.error.find("DEADLOCK") != std::string::npos);
    MultiCoreCmdBuffer ok(4, 0);
    for (int i = 0; i < 50; ++i) ok.emit_all_cores_barrier(5);
    auto req = f.build(ok);
    ASSERT_TRUE(f.run(req).ok);
    req.cmd_groups[0][0].gdma_cmd_num--;
    ASSERT_TRUE(!f.run(req).ok);
}

TEST_CASE(isa_tag_does_not_escape_to_next_allocation) {
    Fixture f;
    uint64_t dst = f.upload(8);
    uint64_t adjacent = f.upload(8);
    ASSERT_EQ(adjacent, dst + 4096);
    auto write_at = [&](uint64_t offset) {
        MultiCoreCmdBuffer cmd(1, 0);
        DmaTensorDesc d;
        d.fill_constant_en = 1;
        d.constant_value = 0x5a;
        d.dst_addr = make_tagged_addr(4, offset);
        cmd.core(0).emit_dma_tensor(d);
        auto req = f.build(cmd);
        req.outputs.push_back({dst, make_tagged_addr(4, 0), 8});
        return f.run(req).ok;
    };
    ASSERT_TRUE(write_at(7));
    ASSERT_TRUE(!write_at(8));
    ASSERT_TRUE(!write_at(4096));
    uint8_t value = 0;
    ASSERT_TRUE(f.ion.read(dst + 7, &value, 1));
    ASSERT_EQ(value, 0x5a);
    ASSERT_TRUE(f.ion.read(adjacent, &value, 1));
    ASSERT_EQ(value, 0);
}

TEST_CASE(isa_rejects_unsafe_shapes_and_unsupported_modes) {
    Fixture f;
    auto rejects = [&](auto emit) {
        MultiCoreCmdBuffer cmd(1, 0);
        emit(cmd.core(0));
        ASSERT_TRUE(!f.run(f.build(cmd)).ok);
    };
    Mm2Desc mm;
    mm.res0_w = 2; // B has only one row
    rejects([&](auto& c) { c.emit_mm2(mm); });
    mm.tsk_eu_typ = Mm2EuType::NN;
    rejects([&](auto& c) { c.emit_mm2(mm); });
    mm.opd1_w = mm.res0_w = mm.res0_c = UINT16_MAX;
    rejects([&](auto& c) { c.emit_mm2(mm); });
    RqDqDesc dq;
    dq.opd2_n_str = 32;
    rejects([&](auto& c) { c.emit_rq_dq(dq); });
    DmaTensorDesc d;
    d.fill_constant_en = 1;
    d.dst_addr = make_lmem_dma_addr(0);
    d.sp_func = DmaSpFunc::Transpose;
    rejects([&](auto& c) { c.emit_dma_tensor(d); });
    d.sp_func = DmaSpFunc::None;
    d.default_lanemask1 = 0;
    rejects([&](auto& c) { c.emit_dma_tensor(d); });
    d.default_lanemask1 = UINT32_MAX;
    d.dst_addr = make_lmem_dma_addr(kLmemSize);
    rejects([&](auto& c) { c.emit_dma_tensor(d); });
    d.dst_addr = make_lmem_dma_addr(0);
    d.dst_nsize = d.dst_csize = d.dst_hsize = d.dst_wsize = UINT16_MAX;
    rejects([&](auto& c) { c.emit_dma_tensor(d); });
    DmaGeneralDesc copy;
    copy.src_nsize = copy.src_csize = copy.src_hsize = UINT16_MAX;
    copy.src_wsize = UINT32_MAX;
    rejects([&](auto& c) { c.emit_dma_general(copy); });
    DmaGatherDesc gather;
    gather.src_cstride = gather.src_csize = gather.dst_csize = UINT32_MAX;
    rejects([&](auto& c) { c.emit_dma_gather(gather); });
}

TEST_CASE(isa_unsupported_instructions_also_fail_in_timing_mode) {
    Fixture f;
    SimIsaExecutor timing{SimExecMode::TimingOnly, false, nullptr, nullptr};
    auto rejects = [&](auto emit) {
        MultiCoreCmdBuffer cmd(1, 0);
        emit(cmd.core(0));
        const auto req = f.build(cmd);
        ASSERT_TRUE(!f.run(req).ok);
        ASSERT_TRUE(!timing.execute_single_chip(0, f.ion, f.cache, req).ok);
    };
    TiuSysDesc sys;
    sys.tsk_eu_typ = SysEuType::RandSeed;
    rejects([&](auto& c) { c.emit_tiu_sys(sys); });
    rejects([](auto& c) { c.emit_dma_sys(DmaSysDesc::wait_msg(0, 0, 0)); });
    ReduceDesc reduce;
    reduce.tsk_lane_num = 1;
    rejects([&](auto& c) { c.emit_reduce(reduce); });
    DmaTensorDesc dma;
    dma.sp_func = DmaSpFunc::Transpose;
    rejects([&](auto& c) { c.emit_dma_tensor(dma); });
}

TEST_CASE(isa_overlapping_byte_rows_use_original_input_and_signed_shift_count) {
    Fixture f;
    auto check = [&](ArEuType op, int amount, int expected) {
        MultiCoreCmdBuffer cmd(1, 0);
        auto& c = cmd.core(0);
        std::array<uint8_t, 37> result{};
        DmaTensorDesc fill;
        fill.fill_constant_en = 1;
        fill.dst_addr = make_lmem_dma_addr(0);
        fill.dst_wsize = result.size();
        fill.constant_value = 0x81;
        c.emit_dma_tensor(fill);
        ArDesc ar;
        ar.tsk_eu_typ = op;
        ar.opt_opd0_prec = ar.opt_opd1_prec = ar.opt_res0_prec = TiuPrec::Int8;
        ar.opt_opd1_const = 1;
        ar.opd1_addr = static_cast<uint8_t>(amount);
        ar.res0_addr = 1;
        ar.res0_w = result.size();
        c.emit_ar(ar);
        DmaTensorDesc out;
        out.src_addr = make_lmem_dma_addr(1);
        out.dst_addr = f.upload(result.size());
        out.src_wsize = out.dst_wsize = result.size();
        c.emit_dma_tensor(out);
        ASSERT_TRUE(f.run(f.build(cmd)).ok);
        ASSERT_TRUE(f.ion.read(out.dst_addr, result.data(), result.size()));
        for (auto value : result) ASSERT_EQ(value, expected);
    };
    check(ArEuType::ArithShift, -1, 0xc0);
    check(ArEuType::ArithShift, -128, 0xff);
    check(ArEuType::LogicShift, -1, 0x40);
    check(ArEuType::LogicShift, 8, 0);
    check(ArEuType::Xor, 0xff, 0x7e);
    check(ArEuType::Add, 0x7f, 0);
}

TEST_CASE(isa_dq2_partial_group_odd_int4_and_unaligned_scalars) {
    Fixture f;
    MultiCoreCmdBuffer cmd(1, 0);
    auto& c = cmd.core(0);
    DmaTensorDesc fill;
    fill.fill_constant_en = 1;
    fill.dst_addr = make_lmem_dma_addr(0);
    fill.dst_wsize = 17;
    fill.constant_value = 0xfe;
    c.emit_dma_tensor(fill);
    fill.src_data_format = DmaFormat::Int32;
    fill.dst_addr = make_lmem_dma_addr(65);
    fill.dst_wsize = 2;
    fill.constant_value = uint32_t{f32_to_bf16(2.0f)} << 16;
    c.emit_dma_tensor(fill);
    RqDqDesc dq;
    dq.res0_w = 33;
    dq.opt_opd0_sign = 1;
    dq.opd1_addr = 65;
    dq.res0_addr = 129;
    c.emit_rq_dq(dq);
    DmaTensorDesc d;
    d.src_data_format = DmaFormat::Bf16;
    d.src_wsize = d.dst_wsize = dq.res0_w;
    d.src_addr = make_lmem_dma_addr(dq.res0_addr);
    d.dst_addr = f.upload(d.dst_wsize * 2);
    c.emit_dma_tensor(d);
    ASSERT_TRUE(f.run(f.build(cmd)).ok);
    std::array<uint16_t, 33> result{};
    ASSERT_TRUE(f.ion.read(d.dst_addr, result.data(), sizeof(result)));
    for (size_t i = 0; i < result.size(); ++i) ASSERT_EQ(bf16_to_f32(result[i]), i % 2 ? -2.f : -4.f);
}

TEST_CASE(isa_integer_saturation_and_signed_shifts) {
    Fixture f;
    auto eval = [&](ArEuType op, uint32_t a, uint32_t b, bool sign = true) {
        MultiCoreCmdBuffer cmd(1, 0);
        ArDesc ar;
        ar.tsk_eu_typ = op;
        ar.opt_opd0_const = ar.opt_opd1_const = 1;
        ar.opt_opd0_sign = ar.opt_opd1_sign = ar.opt_res0_sign = sign;
        ar.opt_opd0_prec = ar.opt_opd1_prec = ar.opt_res0_prec = TiuPrec::Int32;
        ar.opd0_addr = a;
        ar.opd1_addr = b;
        cmd.core(0).emit_ar(ar);
        DmaTensorDesc d;
        d.src_addr = make_lmem_dma_addr(0);
        d.dst_addr = f.upload(4);
        d.src_data_format = DmaFormat::Int32;
        cmd.core(0).emit_dma_tensor(d);
        ASSERT_TRUE(f.run(f.build(cmd)).ok);
        uint32_t out = 0;
        ASSERT_TRUE(f.ion.read(d.dst_addr, &out, 4));
        return out;
    };
    ASSERT_EQ(eval(ArEuType::AddSatu, INT32_MAX, 1), uint32_t{INT32_MAX});
    ASSERT_EQ(eval(ArEuType::SubSatu, 0, 1, false), 0u);
    ASSERT_EQ(eval(ArEuType::MulSatu, UINT32_MAX, UINT32_MAX, false), UINT32_MAX);
    ASSERT_EQ(eval(ArEuType::Mul, UINT32_MAX, UINT32_MAX, false), 1u);
    ASSERT_EQ(eval(ArEuType::ArithShift, -3, 1), static_cast<uint32_t>(-6));
    ASSERT_EQ(eval(ArEuType::ArithShift, -3, INT32_MIN), UINT32_MAX);
    ASSERT_EQ(eval(ArEuType::LogicShift, -3, INT32_MIN), 0u);
}

TEST_CASE(isa_timing_router_restarts_with_executor) {
    Fixture f;
    MultiCoreCmdBuffer cmd(1, 0);
    DmaTensorDesc d;
    d.src_data_format = DmaFormat::Int32;
    d.src_addr = make_tagged_addr(11, 256);
    d.src_wsize = d.dst_wsize = 16;
    d.dst_addr = make_lmem_dma_addr(0);
    cmd.core(0).emit_dma_tensor(d);
    d.src_addr = make_lmem_dma_addr(0);
    d.dst_addr = make_tagged_addr(11, 0);
    d.dst_wsize = d.src_wsize = 5;
    d.src_csize = d.dst_csize = 8;
    d.dst_cstride = 5;
    cmd.core(0).emit_dma_tensor(d);
    auto req = f.build(cmd);
    const auto addr = f.upload(512);
    req.outputs.push_back({addr, make_tagged_addr(11, 0), 512});
    auto run = [&](SimIsaExecutor& ex) {
        ASSERT_TRUE(ex.execute_single_chip(0, f.ion, f.cache, req).ok);
        std::array<uint32_t, 40> rows{};
        ASSERT_TRUE(f.ion.read(addr, rows.data(), sizeof(rows)));
        for (size_t i = 0; i < rows.size(); i += 5) {
            ASSERT_TRUE(rows[i] < 16 && rows[i+1] < 16 && rows[i] != rows[i+1]);
        }
        return rows;
    };
    SimIsaExecutor a(SimExecMode::TimingOnly, false, nullptr, nullptr);
    SimIsaExecutor b(SimExecMode::TimingOnly, false, nullptr, nullptr);
    auto first = run(a);
    ASSERT_TRUE(first != run(a));
    ASSERT_TRUE(first == run(b));
}

} // namespace

int main() {
    return test_fw::run_all("test_sim_isa");
}
