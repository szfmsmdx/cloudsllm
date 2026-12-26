#include "cloudsllm/moe_layout.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>

int main() {
    using namespace cloudsllm::moe::layout;
    constexpr float code[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned b = 0; b < 256; ++b) {
        const auto raw = (0x01010101u * b) ^ 0xa538fd17u;
        const auto w = encode(raw);
        const std::array fields{extract<0>(w), extract<1>(w), extract<2>(w), extract<3>(w)};
        for (int j = 0; j < 8; ++j) {
            const auto nibble = (raw >> (4 * j)) & 15u;
            const auto bits = (fields[j / 2] >> (16 * (j % 2))) << 16;
            const float small = std::bit_cast<float>(bits);
            const float exact = (nibble & 8u) ? -code[nibble & 7u] : code[nibble];
            if (std::signbit(small) != std::signbit(exact))
                throw std::runtime_error("Packed FP4 sign mismatch");
            for (int e = 0; e < 255; ++e) {
                float result = e <= 128 ? std::ldexp(small, e - 1)
                                        : std::ldexp(std::ldexp(small, 126), e - 127);
                if (result != std::ldexp(exact, e - 127))
                    throw std::runtime_error("Packed FP4 value or scale mismatch");
            }
        }
    }
}
