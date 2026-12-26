#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace cloudsllm::reference {

// CPU numerical oracle for one routed-expert projection y = W x.
// Contiguous rows in compressed-tensors order, low nibble first. Each E8M0
// byte scales 32 E2M1 values. The output must not overlap any input.
inline void mxfp4_linear(std::span<const std::uint8_t> packed,
                         std::span<const std::uint8_t> scales,
                         std::span<const float> x, std::span<float> y) {
    constexpr std::size_t block = 32;
    constexpr float values[] = {
        0, .5, 1, 1.5, 2, 3, 4, 6, -0.f, -.5, -1, -1.5, -2, -3, -4, -6,
    };
    const auto groups = x.size() / block;
    if (x.empty() || y.empty() || x.size() % block ||
        packed.size() % (block / 2) || packed.size() / (block / 2) != scales.size() ||
        scales.size() % groups || scales.size() / groups != y.size()) {
        throw std::invalid_argument("Inconsistent MXFP4 matrix or scale dimensions");
    }
    for (std::size_t row = 0; row < y.size(); ++row) {
        double sum = 0;
        for (std::size_t group = 0; group < groups; ++group) {
            const std::size_t index = row * groups + group;
            const int exponent = scales[index];
            if (exponent == 255) throw std::invalid_argument("E8M0 NaN scale");
            double dot = 0;
            for (std::size_t i = 0; i < block; i += 2) {
                const auto byte = packed[index * (block / 2) + i / 2];
                const auto col = group * block + i;
                dot += static_cast<double>(x[col]) * values[byte & 15];
                dot += static_cast<double>(x[col + 1]) * values[byte >> 4];
            }
            sum += std::ldexp(dot, exponent - 127);
        }
        y[row] = static_cast<float>(sum);
    }
}

}  // namespace cloudsllm::reference
