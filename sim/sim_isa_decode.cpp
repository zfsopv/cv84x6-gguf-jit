#include "sim_isa_decode.hpp"

#include "cv84x6/bitpack.hpp"

#include <cstring>
#include <sstream>

namespace cv84x6::sim {

uint32_t sim_tiu_prec_bits(TiuPrec p) noexcept {
    switch (p) {
        case TiuPrec::Int4:
        case TiuPrec::Fp4:
            return 4u;
        case TiuPrec::Int8:
        case TiuPrec::Fp8:
            return 8u;
        case TiuPrec::Bf16:
        case TiuPrec::Int16:
            return 16u;
        case TiuPrec::Fp32:
        case TiuPrec::Int32:
            return 32u;
    }
    return 8u;
}

uint32_t sim_dma_format_bits(DmaFormat f) noexcept {
    switch (f) {
        case DmaFormat::Int4:
            return 4u;
        case DmaFormat::Int8:
        case DmaFormat::Fp8:
            return 8u;
        case DmaFormat::Fp16:
        case DmaFormat::Bf16:
        case DmaFormat::Int16:
            return 16u;
        case DmaFormat::Fp32:
        case DmaFormat::Int32:
            return 32u;
    }
    return 8u;
}

namespace {

inline uint32_t bdc_size_for_type(uint8_t tsk_typ, SimBdcKind& kind) noexcept {
    switch (tsk_typ) {
        case 2:  kind = SimBdcKind::Mm2;    return Mm2Desc::kSize;
        case 3:  kind = SimBdcKind::Ar;     return ArDesc::kSize;
        case 4:  kind = SimBdcKind::RqDq;   return RqDqDesc::kSize;
        case 5:  kind = SimBdcKind::CwBc;   return CwBcDesc::kSize;
        case 9:  kind = SimBdcKind::Sfu;    return SfuDesc::kSize;
        case 11: kind = SimBdcKind::Reduce; return ReduceDesc::kSize;
        case 13: kind = SimBdcKind::Cmp;    return CmpDesc::kSize;
        case 15: kind = SimBdcKind::Sys;    return TiuSysDesc::kSize;
        default: kind = SimBdcKind::Unknown; return 0u;
    }
}

inline uint32_t gdma_size_for_type(uint8_t cmd_type, SimGdmaKind& kind) noexcept {
    switch (cmd_type) {
        case 0:  kind = SimGdmaKind::Tensor;  return DmaTensorDesc::kSize;
        case 1:  kind = SimGdmaKind::Matrix;  return DmaMatrixDesc::kSize;
        case 3:  kind = SimGdmaKind::General; return DmaGeneralDesc::kSize;
        case 6:  kind = SimGdmaKind::Sys;     return DmaSysDesc::kSize;
        case 7:  kind = SimGdmaKind::Gather;  return DmaGatherDesc::kSize;
        default: kind = SimGdmaKind::Unknown; return 0u;
    }
}

inline uint32_t cdma_size_for_type(uint8_t cmd_type, SimCdmaKind& kind) noexcept {
    switch (cmd_type) {
        case 0:  kind = SimCdmaKind::Send; return CdmaSendDesc::kSize;
        case 4:  kind = SimCdmaKind::Recv; return CdmaRecvDesc::kSize;
        case 7:  kind = SimCdmaKind::Sys;  return CdmaSysDesc::kSize;
        default: kind = SimCdmaKind::Unknown; return 0u;
    }
}

} // namespace

bool decode_sim_bdc_stream(const uint8_t* data, size_t size,
                           std::vector<SimDecodedBdc>& out, std::string* err) {
    out.clear();
    if (data == nullptr || size == 0 || size > UINT32_MAX) {
        if (err) *err = "Empty or oversized BDC command stream";
        return false;
    }
    if ((size % kCmdAlignBytes) != 0) {
        if (err) {
            *err = "BDC stream size " + std::to_string(size) +
                   " is not aligned to " + std::to_string(kCmdAlignBytes) + "B";
        }
        return false;
    }

    size_t off = 0;
    uint32_t cmd_id = 0;
    bool saw_end = false;
    out.reserve(size / 48u + 4u);

    while (off < size) {
        if (off + 8u > size) {
            if (err) *err = "Truncated BDC header at offset " + std::to_string(off);
            return false;
        }
        const uint8_t tsk_typ = static_cast<uint8_t>(read_bits(data + off, size - off, 41, 4));
        const uint8_t tsk_eu = static_cast<uint8_t>(read_bits(data + off, size - off, 45, 5));
        SimBdcKind kind = SimBdcKind::Unknown;
        const uint32_t sz = bdc_size_for_type(tsk_typ, kind);
        if (sz == 0u || off + sz > size) {
            if (err) {
                std::ostringstream oss;
                oss << "Invalid/truncated BDC descriptor at offset " << off
                    << " (tsk_typ=" << static_cast<int>(tsk_typ)
                    << ", tsk_eu=" << static_cast<int>(tsk_eu) << ")";
                *err = oss.str();
            }
            return false;
        }

        const uint8_t* p = data + off;
        SimDecodedBdc dec;
        dec.kind = kind;
        dec.byte_offset = static_cast<uint32_t>(off);
        dec.byte_size = sz;
        dec.cmd_id = ++cmd_id;
        dec.tsk_typ = tsk_typ;
        dec.tsk_eu_typ = tsk_eu;
        dec.dep_raw = static_cast<uint32_t>(read_bits(p, sz, 17, 23));
        dec.dep_enable = ((dec.dep_raw & kCmdIdDepEnable) != 0u);
        dec.dep_id = dec.dep_raw & 0xFFFFFu;

        switch (kind) {
            case SimBdcKind::Mm2: {
                auto& d = dec.mm2;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.opt_opd4_const = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.opt_opd5_const = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.opt_relu = static_cast<uint8_t>(read_bits(p, sz, 4, 1));
                d.opt_rq = static_cast<uint8_t>(read_bits(p, sz, 5, 1));
                d.opt_opd2_prec = static_cast<TiuPrec>(read_bits(p, sz, 6, 3));
                d.opt_opd1_prec = static_cast<TiuPrec>(read_bits(p, sz, 9, 3));
                d.opt_opd2_sign = static_cast<uint8_t>(read_bits(p, sz, 14, 1));
                d.op_code = static_cast<uint8_t>(read_bits(p, sz, 15, 2));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<Mm2EuType>(tsk_eu);
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd1_sign = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 52, 3));
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 55, 1));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 56, 3));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.opt_opd2_const = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 64, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 80, 16));
                d.opd1_c = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.opd1_w = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 128, 3));
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 131, 1));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 132, 1));
                d.opt_res_add = static_cast<uint8_t>(read_bits(p, sz, 133, 1));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 134, 25));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 159, 1));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                break;
            }
            case SimBdcKind::Ar: {
                auto& d = dec.ar;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 1, 16));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<ArEuType>(tsk_eu);
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_opd2_const = static_cast<uint8_t>(read_bits(p, sz, 52, 1));
                d.tsk_opd_num = static_cast<uint8_t>(read_bits(p, sz, 53, 2));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 55, 1));
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 56, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.opt_opd1_prec = static_cast<TiuPrec>(read_bits(p, sz, 70, 3));
                d.opt_opd2_prec = static_cast<TiuPrec>(read_bits(p, sz, 73, 3));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 76, 1));
                d.opt_opd1_sign = static_cast<uint8_t>(read_bits(p, sz, 77, 1));
                d.short_res0_str = static_cast<ShortStride>(read_bits(p, sz, 78, 3));
                d.short_opd0_str = static_cast<ShortStride>(read_bits(p, sz, 81, 3));
                d.short_opd1_str = static_cast<ShortStride>(read_bits(p, sz, 84, 3));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 87, 3));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.res0_n_str = static_cast<uint32_t>(read_bits(p, sz, 288, 18));
                d.res0_c_str = static_cast<uint32_t>(read_bits(p, sz, 306, 18));
                d.opd0_n_str = static_cast<uint32_t>(read_bits(p, sz, 324, 18));
                d.opd0_c_str = static_cast<uint32_t>(read_bits(p, sz, 342, 18));
                d.opd1_n_str = static_cast<uint32_t>(read_bits(p, sz, 360, 18));
                d.opd1_c_str = static_cast<uint32_t>(read_bits(p, sz, 378, 18));
                d.res0_h_str = static_cast<uint32_t>(read_bits(p, sz, 396, 18));
                d.res0_w_str = static_cast<uint32_t>(read_bits(p, sz, 414, 18));
                d.opd0_h_str = static_cast<uint32_t>(read_bits(p, sz, 432, 18));
                d.opt_opd2_sign = static_cast<uint8_t>(read_bits(p, sz, 450, 1));
                d.opd0_w_str = static_cast<uint32_t>(read_bits(p, sz, 454, 18));
                d.opd1_h_str = static_cast<uint32_t>(read_bits(p, sz, 472, 18));
                d.opd1_w_str = static_cast<uint32_t>(read_bits(p, sz, 490, 18));
                break;
            }
            case SimBdcKind::RqDq: {
                auto& d = dec.rq_dq;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<RqDqEuType>(tsk_eu);
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 52, 3));
                d.short_opd0_str = static_cast<uint8_t>(read_bits(p, sz, 56, 3));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 67, 6));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 74, 26));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 100, 27));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 127, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 160, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 176, 16));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.res1_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                break;
            }
            case SimBdcKind::CwBc: {
                auto& d = dec.cw_bc;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 1, 16));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<CwBcEuType>(tsk_eu);
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 50, 3));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 64, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 80, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.opd0_c = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.opd0_w = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                break;
            }
            case SimBdcKind::Sfu: {
                auto& d = dec.sfu;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<SfuEuType>(tsk_eu);
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 70, 2));
                d.short_opd1_str = static_cast<uint8_t>(read_bits(p, sz, 72, 3));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 75, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 80, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.opd1_n = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.res1_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.opd1_n_str = static_cast<uint16_t>(read_bits(p, sz, 320, 16));
                d.opd1_c_str = static_cast<uint16_t>(read_bits(p, sz, 336, 16));
                d.opd1_h_str = static_cast<uint16_t>(read_bits(p, sz, 352, 16));
                d.opd1_w_str = static_cast<uint16_t>(read_bits(p, sz, 368, 16));
                d.opd3_addr = static_cast<uint32_t>(read_bits(p, sz, 384, 32));
                break;
            }
            case SimBdcKind::Reduce: {
                auto& d = dec.reduce;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<ReduceEuType>(tsk_eu);
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 60, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 64, 1));
                d.opt_relu = static_cast<uint8_t>(read_bits(p, sz, 65, 1));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 66, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 70, 3));
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 73, 1));
                d.short_res0_str = static_cast<ShortStride>(read_bits(p, sz, 74, 3));
                d.short_opd0_str = static_cast<ShortStride>(read_bits(p, sz, 77, 3));
                d.tsk_lane_num = read_bits(p, sz, 80, 64);
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 160, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 176, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 192, 16));
                d.opd0_n = static_cast<uint16_t>(read_bits(p, sz, 208, 16));
                d.opd0_c = static_cast<uint16_t>(read_bits(p, sz, 224, 16));
                d.opd0_h = static_cast<uint16_t>(read_bits(p, sz, 240, 16));
                d.opd0_w = static_cast<uint16_t>(read_bits(p, sz, 256, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                break;
            }
            case SimBdcKind::Cmp: {
                auto& d = dec.cmp;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<CmpEuType>(tsk_eu);
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_opd2_const = static_cast<uint8_t>(read_bits(p, sz, 52, 1));
                d.opt_opd3_const = static_cast<uint8_t>(read_bits(p, sz, 53, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opt_opd2_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.short_opd0_str = static_cast<ShortStride>(read_bits(p, sz, 70, 3));
                d.short_opd1_str = static_cast<ShortStride>(read_bits(p, sz, 73, 3));
                d.opt_opd2_sign = static_cast<uint8_t>(read_bits(p, sz, 126, 1));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 127, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 160, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 176, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.res1_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                d.opd3_addr = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.opd1_n_str = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.opd1_c_str = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.opd1_h_str = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                d.opd1_w_str = static_cast<uint16_t>(read_bits(p, sz, 432, 16));
                break;
            }
            case SimBdcKind::Sys: {
                auto& d = dec.sys;
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<SysEuType>(tsk_eu);
                d.reg_vld = static_cast<uint8_t>(read_bits(p, sz, 50, 2));
                d.reg_idx = static_cast<uint8_t>(read_bits(p, sz, 52, 7));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.imm = read_bits(p, sz, 64, 64);
                break;
            }
            default:
                return false;
        }

        out.push_back(dec);
        off += sz;
        if (kind == SimBdcKind::Sys && dec.sys.tsk_eu_typ == SysEuType::End) {
            saw_end = true;
            break;
        }
    }
    if (!saw_end) {
        if (err) *err = "BDC stream missing TiuSys::End terminator";
        return false;
    }
    return true;
}

bool decode_sim_gdma_stream(const uint8_t* data, size_t size,
                            std::vector<SimDecodedGdma>& out, std::string* err) {
    out.clear();
    if (data == nullptr || size == 0 || size > UINT32_MAX) {
        if (err) *err = "Empty or oversized GDMA command stream";
        return false;
    }
    if ((size % kCmdAlignBytes) != 0) {
        if (err) {
            *err = "GDMA stream size " + std::to_string(size) +
                   " is not aligned to " + std::to_string(kCmdAlignBytes) + "B";
        }
        return false;
    }

    size_t off = 0;
    uint32_t cmd_id = 0;
    bool saw_end = false;
    out.reserve(size / 96u + 4u);

    while (off < size) {
        if (off + 16u > size) {
            if (err) *err = "Truncated GDMA header at offset " + std::to_string(off);
            return false;
        }
        const uint8_t cmd_type = static_cast<uint8_t>(read_bits(data + off, size - off, 32, 5));
        const uint8_t sp_func = static_cast<uint8_t>(read_bits(data + off, size - off, 37, 3));
        SimGdmaKind kind = SimGdmaKind::Unknown;
        const uint32_t sz = gdma_size_for_type(cmd_type, kind);
        if (sz == 0u || off + sz > size) {
            if (err) {
                std::ostringstream oss;
                oss << "Invalid/truncated GDMA descriptor at offset " << off
                    << " (cmd_type=" << static_cast<int>(cmd_type)
                    << ", sp_func=" << static_cast<int>(sp_func) << ")";
                *err = oss.str();
            }
            return false;
        }

        const uint8_t* p = data + off;
        SimDecodedGdma dec;
        dec.kind = kind;
        dec.byte_offset = static_cast<uint32_t>(off);
        dec.byte_size = sz;
        dec.cmd_id = ++cmd_id;
        dec.cmd_type = cmd_type;
        dec.sp_func = sp_func;
        dec.dep_raw = static_cast<uint32_t>(read_bits(p, sz, 64, 21));
        dec.dep_enable = ((dec.dep_raw & kCmdIdDepEnable) != 0u);
        dec.dep_id = dec.dep_raw & 0xFFFFFu;

        switch (kind) {
            case SimGdmaKind::Tensor: {
                auto& d = dec.tensor;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = static_cast<DmaSpFunc>(sp_func);
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_nstride = static_cast<uint32_t>(read_bits(p, sz, 128, 32));
                d.src_cstride = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.src_hstride = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.src_wstride = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.dst_nstride = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.dst_cstride = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.dst_hstride = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                d.dst_wstride = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.src_nsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.src_csize = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.src_hsize = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                d.src_wsize = static_cast<uint16_t>(read_bits(p, sz, 432, 16));
                d.dst_nsize = static_cast<uint16_t>(read_bits(p, sz, 448, 16));
                d.dst_csize = static_cast<uint16_t>(read_bits(p, sz, 464, 16));
                d.dst_hsize = static_cast<uint16_t>(read_bits(p, sz, 480, 16));
                d.dst_wsize = static_cast<uint16_t>(read_bits(p, sz, 496, 16));
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.reduce_enable = static_cast<uint8_t>(read_bits(p, sz, 640, 1));
                d.reduce_opcode = static_cast<uint8_t>(read_bits(p, sz, 641, 3));
                d.reduce_op_sum = static_cast<uint8_t>(read_bits(p, sz, 644, 1));
                d.scale_const_val = static_cast<uint16_t>(read_bits(p, sz, 656, 16));
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case SimGdmaKind::Matrix: {
                auto& d = dec.matrix;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = sp_func;
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_nstride = static_cast<uint32_t>(read_bits(p, sz, 128, 32));
                d.src_cstride = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.src_hstride = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.src_wstride = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.dst_nstride = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.dst_cstride = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.dst_hstride = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                d.dst_wstride = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.src_nsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.src_csize = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.src_hsize = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                d.src_wsize = static_cast<uint16_t>(read_bits(p, sz, 432, 16));
                d.dst_nsize = static_cast<uint16_t>(read_bits(p, sz, 448, 16));
                d.dst_csize = static_cast<uint16_t>(read_bits(p, sz, 464, 16));
                d.dst_hsize = static_cast<uint16_t>(read_bits(p, sz, 480, 16));
                d.dst_wsize = static_cast<uint16_t>(read_bits(p, sz, 496, 16));
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case SimGdmaKind::General: {
                auto& d = dec.general;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = sp_func;
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_nsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.src_csize = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.src_hsize = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                const uint32_t w_lo = static_cast<uint32_t>(read_bits(p, sz, 432, 16));
                const uint32_t w_hi = static_cast<uint32_t>(read_bits(p, sz, 496, 16));
                d.src_wsize = (w_hi << 16) | w_lo;
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case SimGdmaKind::Gather: {
                auto& d = dec.gather;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = sp_func;
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_cstride = static_cast<uint32_t>(read_bits(p, sz, 128, 32));
                const uint32_t src_hs_word = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.src_hstride = static_cast<uint16_t>(src_hs_word & 0xFFFFu);
                d.dst_cstride = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                const uint32_t dst_hs_word = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.dst_hstride = static_cast<uint16_t>(dst_hs_word & 0xFFFFu);
                d.index_cstride = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.start_point = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                const uint32_t idx_c_hi = static_cast<uint32_t>(read_bits(p, sz, 320, 16));
                const uint32_t src_c_lo = static_cast<uint32_t>(read_bits(p, sz, 336, 16));
                d.src_csize = (src_hs_word & 0xFFFF0000u) | src_c_lo;
                d.src_hsize = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.src_wsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                const uint32_t dst_c_lo = static_cast<uint32_t>(read_bits(p, sz, 400, 16));
                d.dst_csize = (dst_hs_word & 0xFFFF0000u) | dst_c_lo;
                d.dst_hsize = static_cast<uint32_t>(read_bits(p, sz, 416, 32));
                d.dst_wsize = static_cast<uint16_t>(read_bits(p, sz, 448, 16));
                const uint32_t idx_c_lo = static_cast<uint32_t>(read_bits(p, sz, 464, 16));
                d.index_csize = (idx_c_hi << 16) | idx_c_lo;
                d.index_hsize = static_cast<uint32_t>(read_bits(p, sz, 480, 32));
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.index_addr = read_bits(p, sz, 640, 45);
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case SimGdmaKind::Sys: {
                auto& d = dec.sys;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = static_cast<DmaSysSpFunc>(sp_func);
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<uint8_t>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                break;
            }
            default:
                return false;
        }

        out.push_back(dec);
        off += sz;
        if (kind == SimGdmaKind::Sys && dec.sys.sp_func == DmaSysSpFunc::ChainEnd) {
            saw_end = true;
            break;
        }
    }
    if (!saw_end) {
        if (err) *err = "GDMA stream missing DmaSys::ChainEnd terminator";
        return false;
    }
    return true;
}

bool sim_cdma_supported(const CdmaSysDesc& sys) noexcept {
    switch (sys.sp_func) {
        case CdmaSysSpFunc::Nop:
        case CdmaSysSpFunc::ChainEnd: return true;
        case CdmaSysSpFunc::TxSendMsg:
        case CdmaSysSpFunc::TxWaitMsg: return sys.msg_cnt != 0;
    }
    return false;
}

bool sim_cdma_supported(const CdmaSendDesc& send, const CdmaRecvDesc& recv) noexcept {
    const auto fmt = send.src_data_format;
    return send.stride_enable && send.nchw_copy && recv.stride_enable && !recv.nchw_copy &&
           send.psum_op <= 1 && send.n_elems && send.n_elems == recv.n_elems &&
           fmt == recv.dst_data_format && fmt <= DmaFormat::Fp8 && fmt != DmaFormat::Int4 &&
           recv.reduce_op <= CdmaReduceOp::Add &&
           (recv.reduce_op == CdmaReduceOp::Nop || fmt == DmaFormat::Bf16 || fmt == DmaFormat::Fp32);
}

bool decode_sim_cdma_stream(const uint8_t* data, size_t max_bytes, uint32_t expected_cmd_count,
                            std::vector<SimDecodedCdma>& out, std::string* err) {
    out.clear();
    if (data == nullptr || max_bytes == 0) {
        if (err) *err = "Empty CDMA command stream";
        return false;
    }

    size_t off = 0;
    uint32_t cmd_id = 0;
    bool saw_end = false;
    if (expected_cmd_count > max_bytes / CdmaSysDesc::kSize) {
        if (err) *err = "CDMA count exceeds available bytes";
        return false;
    }
    while (max_bytes - off >= CdmaSysDesc::kSize && off <= UINT32_MAX &&
           (!expected_cmd_count || cmd_id < expected_cmd_count)) {
        const uint8_t cmd_type = static_cast<uint8_t>(read_bits(data + off, max_bytes - off, 4, 4));
        const uint8_t sp_func = static_cast<uint8_t>(read_bits(data + off, max_bytes - off, 8, 4));
        SimCdmaKind kind = SimCdmaKind::Unknown;
        const uint32_t sz = cdma_size_for_type(cmd_type, kind);
        if (sz == 0u || sz > max_bytes - off) {
            if (err) {
                std::ostringstream oss;
                oss << "Invalid/truncated CDMA descriptor at offset " << off
                    << " (cmd_type=" << static_cast<int>(cmd_type) << ")";
                *err = oss.str();
            }
            return false;
        }

        const uint8_t* p = data + off;
        SimDecodedCdma dec;
        dec.kind = kind;
        dec.byte_offset = static_cast<uint32_t>(off);
        dec.byte_size = sz;
        dec.cmd_id = ++cmd_id;
        dec.cmd_type = cmd_type;
        dec.sp_func = sp_func;

        switch (kind) {
            case SimCdmaKind::Send: {
                auto& d = dec.send;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_type = cmd_type;
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 12, 4));
                const uint64_t hi = read_bits(p, sz, 16, 13);
                d.psum_op = static_cast<uint8_t>(read_bits(p, sz, 29, 3));
                d.n_elems = static_cast<uint32_t>(read_bits(p, sz, 32, 32));
                const uint64_t lo = read_bits(p, sz, 224, 32);
                d.src_addr = (hi << 32) | lo;
                break;
            }
            case SimCdmaKind::Recv: {
                auto& d = dec.recv;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_type = cmd_type;
                d.dst_data_format = static_cast<DmaFormat>(read_bits(p, sz, 11, 4));
                const uint64_t hi = read_bits(p, sz, 16, 13);
                d.reduce_op = static_cast<CdmaReduceOp>(read_bits(p, sz, 29, 3));
                d.n_elems = static_cast<uint32_t>(read_bits(p, sz, 32, 32));
                const uint64_t lo = read_bits(p, sz, 224, 32);
                d.dst_addr = (hi << 32) | lo;
                break;
            }
            case SimCdmaKind::Sys: {
                auto& d = dec.sys;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = static_cast<CdmaSysSpFunc>(sp_func);
                d.msg_id = static_cast<uint8_t>(read_bits(p, sz, 32, 8));
                d.msg_cnt = static_cast<uint8_t>(read_bits(p, sz, 40, 4));
                break;
            }
            default:
                return false;
        }

        out.push_back(dec);
        off += sz;
        if (kind == SimCdmaKind::Sys && dec.sys.sp_func == CdmaSysSpFunc::ChainEnd &&
            dec.sys.break_point == 1u) {
            saw_end = true;
            break;
        }
    }
    if (!saw_end || (expected_cmd_count && cmd_id != expected_cmd_count)) {
        if (err) *err = "CDMA stream missing ChainEnd or command count mismatch";
        return false;
    }
    return true;
}

bool deserialize_multi_fullnet_payload(const void* args, size_t size, uint32_t num_cores,
                                       MultiFullnetRequest& out, std::string* err) {
    out.reset_keep_capacity();
    if (!args || size == 0 || !CoreTopology::is_supported_width(num_cores)) {
        if (err) *err = "Invalid multi_fullnet payload arguments or num_cores";
        return false;
    }
    if (size > kMaxMultiFullnetPayloadBytes) {
        if (err) *err = "multi_fullnet payload exceeds 8192B firmware ceiling";
        return false;
    }
    if ((size % num_cores) != 0u) {
        if (err) *err = "multi_fullnet payload size not divisible by num_cores";
        return false;
    }

    const size_t per_core_sz = size / num_cores;
    const auto* base = static_cast<const uint8_t*>(args);
    out.num_cores = num_cores;

    auto read_i32 = [&](const uint8_t*& p, const uint8_t* end, int32_t& v) -> bool {
        if (static_cast<size_t>(end - p) < 4u) return false;
        std::memcpy(&v, p, 4u);
        p += 4u;
        return true;
    };
    auto read_u32 = [&](const uint8_t*& p, const uint8_t* end, uint32_t& v) -> bool {
        if (static_cast<size_t>(end - p) < 4u) return false;
        std::memcpy(&v, p, 4u);
        p += 4u;
        return true;
    };
    auto read_u64 = [&](const uint8_t*& p, const uint8_t* end, uint64_t& v) -> bool {
        if (static_cast<size_t>(end - p) < 8u) return false;
        std::memcpy(&v, p, 8u);
        p += 8u;
        return true;
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint8_t* start = base + static_cast<size_t>(c) * per_core_sz;
        const uint8_t* p = start;
        const uint8_t* end = start + per_core_sz;

        int32_t n_in = 0;
        if (!read_i32(p, end, n_in) || n_in < 0 || n_in > 256) {
            if (err) *err = "Invalid multi_fullnet input count";
            return false;
        }
        std::vector<TensorBinding> ins(static_cast<size_t>(n_in));
        for (int32_t i = 0; i < n_in; ++i) {
            if (!read_u64(p, end, ins[i].user_addr) ||
                !read_u64(p, end, ins[i].compiled_addr) ||
                !read_u32(p, end, ins[i].bytes)) {
                if (err) *err = "Truncated multi_fullnet input binding";
                return false;
            }
        }

        int32_t n_out = 0;
        if (!read_i32(p, end, n_out) || n_out < 0 || n_out > 256) {
            if (err) *err = "Invalid multi_fullnet output count";
            return false;
        }
        std::vector<TensorBinding> outs(static_cast<size_t>(n_out));
        for (int32_t i = 0; i < n_out; ++i) {
            if (!read_u64(p, end, outs[i].user_addr) ||
                !read_u64(p, end, outs[i].compiled_addr) ||
                !read_u32(p, end, outs[i].bytes)) {
                if (err) *err = "Truncated multi_fullnet output binding";
                return false;
            }
        }

        if (c && std::memcmp(base, start, p - start) != 0) {
            if (err) *err = "Inconsistent multi_fullnet tensor bindings";
            return false;
        }
        if (c == 0u) {
            out.inputs = std::move(ins);
            out.outputs = std::move(outs);
        }

        uint64_t bdc_addr = 0, gdma_addr = 0;
        int32_t n_groups = 0;
        if (!read_u64(p, end, bdc_addr) || !read_u64(p, end, gdma_addr) ||
            !read_i32(p, end, n_groups) || n_groups <= 0 || n_groups > 256) {
            if (err) *err = "Invalid multi_fullnet cmd_group header";
            return false;
        }
        if (c && out.cmd_groups[0].size() != static_cast<size_t>(n_groups)) {
            if (err) *err = "Inconsistent multi_fullnet group count";
            return false;
        }
        out.bdc_cmd_addrs[c] = bdc_addr;
        out.gdma_cmd_addrs[c] = gdma_addr;
        out.cmd_groups[c].resize(static_cast<size_t>(n_groups));
        for (int32_t g = 0; g < n_groups; ++g) {
            auto& cg = out.cmd_groups[c][static_cast<size_t>(g)];
            if (!read_i32(p, end, cg.bdc_cmd_num) ||
                !read_i32(p, end, cg.gdma_cmd_num) ||
                !read_u32(p, end, cg.bdc_cmd_bytes) ||
                !read_u32(p, end, cg.gdma_cmd_bytes) ||
                cg.bdc_cmd_num <= 0 || cg.gdma_cmd_num <= 0 ||
                static_cast<uint32_t>(cg.bdc_cmd_num) > cg.bdc_cmd_bytes / TiuSysDesc::kSize ||
                static_cast<uint32_t>(cg.gdma_cmd_num) > cg.gdma_cmd_bytes / DmaSysDesc::kSize ||
                (cg.bdc_cmd_bytes | cg.gdma_cmd_bytes) % kCmdAlignBytes != 0u) {
                if (err) *err = "Invalid multi_fullnet cmd_group desc";
                return false;
            }
        }

        uint64_t coeff_a = 0, neuron_a = 0, io_a = 0, io_off = 0;
        if (!read_u64(p, end, coeff_a) || !read_u64(p, end, neuron_a) ||
            !read_u64(p, end, io_a) || !read_u64(p, end, io_off)) {
            if (err) *err = "Truncated multi_fullnet memory bases";
            return false;
        }
        if (c == 0u) {
            out.coeff_start_addr = coeff_a;
            out.neuron_start_addr = neuron_a;
            out.io_start_addr = io_a;
            out.io_mem_offset = io_off;
        } else if (out.coeff_start_addr != coeff_a || out.neuron_start_addr != neuron_a ||
                   out.io_start_addr != io_a || out.io_mem_offset != io_off) {
            if (err) *err = "Inconsistent multi_fullnet memory bases";
            return false;
        }

        const size_t rem = static_cast<size_t>(end - p);
        constexpr size_t kCdmaTailBytes = sizeof(uint32_t) + 2u * (sizeof(uint32_t) + sizeof(uint64_t)); // 28B
        constexpr size_t kScclBytes = 16u;

        bool has_sccl = false;
        if (rem == kScclBytes + kCdmaTailBytes) {
            has_sccl = true;
        } else if (rem != kCdmaTailBytes) {
            if (err) {
                *err = "Unexpected multi_fullnet core tail length: " + std::to_string(rem) + "B";
            }
            return false;
        }

        if (has_sccl) {
            ScclInitInfo sccl{};
            if (!read_u32(p, end, sccl.chip_num) ||
                !read_u32(p, end, sccl.rank) ||
                !read_u32(p, end, sccl.sccl_algo) ||
                !read_u32(p, end, sccl.chip_map_start)) {
                if (err) *err = "Truncated multi_fullnet SCCL header";
                return false;
            }
            if ((sccl.chip_num != 2u && sccl.chip_num != 4u) || sccl.rank >= sccl.chip_num ||
                (c && (sccl.chip_num != out.sccl.chip_num || sccl.rank != out.sccl.rank ||
                       sccl.sccl_algo != out.sccl.sccl_algo || sccl.chip_map_start != out.sccl.chip_map_start))) {
                if (err) *err = "Invalid or inconsistent multi_fullnet SCCL header";
                return false;
            }
            if (c == 0u) out.sccl = sccl;
        } else if (out.sccl.enabled()) {
            if (err) *err = "Missing multi_fullnet SCCL header";
            return false;
        }

        uint32_t active_cdma_ports = 0;
        std::array<uint32_t, 2> cdma_nums = {0, 0};
        std::array<uint64_t, 2> cdma_addrs = {0, 0};
        if (!read_u32(p, end, active_cdma_ports)) {
            if (err) *err = "Truncated multi_fullnet CDMA header";
            return false;
        }
        if (active_cdma_ports > 2u || (active_cdma_ports && (!has_sccl || c + 1u != num_cores))) {
            if (err) *err = "Invalid multi_fullnet active CDMA ports";
            return false;
        }
        for (size_t k = 0; k < 2u; ++k) {
            if (!read_u32(p, end, cdma_nums[k]) || !read_u64(p, end, cdma_addrs[k]) ||
                (cdma_nums[k] > 0u) != (k < active_cdma_ports) ||
                (cdma_nums[k] && cdma_addrs[k] % kCmdAlignBytes != 0u)) {
                if (err) *err = "Invalid multi_fullnet CDMA port descriptor";
                return false;
            }
        }
        if (c + 1u == num_cores && active_cdma_ports > 0u) {
            out.cdma_cmd_nums = cdma_nums;
            out.cdma_cmd_addrs = cdma_addrs;
        }
    }

    return true;
}

} // namespace cv84x6::sim
