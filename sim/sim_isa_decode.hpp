#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cv84x6::sim {

enum class SimBdcKind : uint8_t {
    Unknown = 0,
    Mm2,     // tsk_typ = 2  (32B)
    Ar,      // tsk_typ = 3  (64B)
    RqDq,    // tsk_typ = 4  (48B)
    CwBc,    // tsk_typ = 5  (32B)
    Sfu,     // tsk_typ = 9  (64B)
    Reduce,  // tsk_typ = 11 (48B)
    Cmp,     // tsk_typ = 13 (64B)
    Sys,     // tsk_typ = 15 (16B)
};

enum class SimGdmaKind : uint8_t {
    Unknown = 0,
    Tensor,  // cmd_type = 0 (96B)
    Matrix,  // cmd_type = 1 (96B)
    General, // cmd_type = 3 (96B)
    Sys,     // cmd_type = 6 (16B)
    Gather,  // cmd_type = 7 (96B)
};

enum class SimCdmaKind : uint8_t {
    Unknown = 0,
    Send,    // cmd_type = 0 (48B)
    Recv,    // cmd_type = 4 (48B)
    Sys,     // cmd_type = 7 (16B)
};

struct SimDecodedBdc {
    SimBdcKind kind = SimBdcKind::Unknown;
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    uint32_t cmd_id = 0;
    uint32_t dep_raw = 0;
    bool dep_enable = false;
    uint32_t dep_id = 0;
    uint8_t tsk_typ = 0;
    uint8_t tsk_eu_typ = 0;

    Mm2Desc mm2{};
    ArDesc ar{};
    RqDqDesc rq_dq{};
    CwBcDesc cw_bc{};
    SfuDesc sfu{};
    ReduceDesc reduce{};
    CmpDesc cmp{};
    TiuSysDesc sys{};
};

struct SimDecodedGdma {
    SimGdmaKind kind = SimGdmaKind::Unknown;
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    uint32_t cmd_id = 0;
    uint32_t dep_raw = 0;
    bool dep_enable = false;
    uint32_t dep_id = 0;
    uint8_t cmd_type = 0;
    uint8_t sp_func = 0;

    DmaTensorDesc tensor{};
    DmaMatrixDesc matrix{};
    DmaGeneralDesc general{};
    DmaGatherDesc gather{};
    DmaSysDesc sys{};
};

struct SimDecodedCdma {
    SimCdmaKind kind = SimCdmaKind::Unknown;
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    uint32_t cmd_id = 0;
    uint8_t cmd_type = 0;
    uint8_t sp_func = 0;

    CdmaSendDesc send{};
    CdmaRecvDesc recv{};
    CdmaSysDesc sys{};
};

// Validate execution separately from wire decoding, which must preserve
// every encoder field including operations the simulator cannot run.
bool sim_cdma_supported(const CdmaSysDesc& sys) noexcept;
bool sim_cdma_supported(const CdmaSendDesc& send, const CdmaRecvDesc& recv) noexcept;

uint32_t sim_tiu_prec_bits(TiuPrec p) noexcept;
uint32_t sim_dma_format_bits(DmaFormat f) noexcept;

bool decode_sim_bdc_stream(const uint8_t* data, size_t size,
                           std::vector<SimDecodedBdc>& out, std::string* err = nullptr);

bool decode_sim_gdma_stream(const uint8_t* data, size_t size,
                            std::vector<SimDecodedGdma>& out, std::string* err = nullptr);

// Decode CDMA stream from ION memory (bounded by max_bytes and expected_cmd_count; stops at ChainEnd).
bool decode_sim_cdma_stream(const uint8_t* data, size_t max_bytes, uint32_t expected_cmd_count,
                            std::vector<SimDecodedCdma>& out, std::string* err = nullptr);

// Deserialize a binary sg_api_multi_fullnet wire payload into MultiFullnetRequest.
// Matches build_multi_fullnet_payload_into() in include/cv84x6/runtime.hpp byte-for-byte.
bool deserialize_multi_fullnet_payload(const void* args, size_t size, uint32_t num_cores,
                                       MultiFullnetRequest& out, std::string* err = nullptr);

} // namespace cv84x6::sim
