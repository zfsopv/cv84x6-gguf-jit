#pragma once

#include "cv84x6/types.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace cv84x6::detail {

// Binary16 has at most 11 significant bits. Rounding the high part to
// BF16 leaves at most three significant bits, and even 2^-24 is normal
// in BF16. Keep the residual as a second input to the same FP32 dot.
inline void split_half_row(const uint16_t* src, uint16_t* dst, uint32_t width) {
    for (uint32_t i = 0; i < width; ++i) {
        const float value = f16_to_f32(src[i]);
        if (!std::isfinite(value))
            throw std::domain_error("non-finite FP16 projection weight");
        dst[i] = f32_to_bf16(value);
        dst[i + width] = f32_to_bf16(value - bf16_to_f32(dst[i]));
    }
}

} // namespace cv84x6::detail
