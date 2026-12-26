#pragma once

#include <cstdint>

namespace cloudsllm::moe::layout {

#if defined(__CUDACC__)
#define CLOUDSLLM_HD __host__ __device__
#else
#define CLOUDSLLM_HD
#endif

// A CTA stages 64 assignments x 64 columns per step. Two 32-column
// fragments for a 16-row warp are contiguous in the prepacked matrix.
namespace panel {
inline constexpr int stages = 3, width = 64, depth = 64;
CLOUDSLLM_HD constexpr int input_row(int warp, int lane, int half) {
    return (warp + 4 * half) * 8 + lane / 4;
}
CLOUDSLLM_HD constexpr int column(int lane, int fragment) {
    return fragment * 32 + (lane % 4) * 8;
}
CLOUDSLLM_HD constexpr int buffer(int step) { return step % stages; }
} // namespace panel

// A 32-bit word holds four adjacent pairs of signed E2M1 nibbles. Each
// 16-bit half below contains one member of every pair. Place the first
// three signs and magnitudes so a shift and mask yield BF16 bit fields.
CLOUDSLLM_HD constexpr std::uint32_t encode(std::uint32_t raw) {
    std::uint32_t word = 0;
    for (int i = 0; i < 4; ++i) {
        const auto b = (raw >> (8 * i)) & 255u;
        const auto pair = (b & 15u) | ((b >> 4) << 16);
        if (i < 3) {
            word |= ((pair & 0x00070007u) << (6 - 3 * i)) |
                    ((pair & 0x00080008u) << (12 - 3 * i));
        } else {
            word |= ((pair & 0x00010001u) << 10) | ((pair & 0x00060006u) << 12) |
                    ((pair & 0x00080008u) << 8);
        }
    }
    return word;
}

// Each result contains two BF16 values scaled by 2^-126, including signed
// zeros and the subnormal 2^-127. Restore the group exponent in the kernel.
template<int Pair>
CLOUDSLLM_HD constexpr std::uint32_t extract(std::uint32_t word) {
    static_assert(Pair >= 0 && Pair < 4);
    if constexpr (Pair < 3) return (word << (3 * Pair)) & 0x81c081c0u;
    return ((word >> 4) & 0x00400040u) | ((word >> 6) & 0x01800180u) |
           ((word << 4) & 0x80008000u);
}

#undef CLOUDSLLM_HD
}  // namespace cloudsllm::moe::layout
