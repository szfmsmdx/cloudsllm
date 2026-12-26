#include "cloudsllm/moe_layout.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>

static void check_panel() {
    using namespace cloudsllm::moe::layout::panel;
    // Every cp.async input vector is 16 bytes, covering eight BF16 values.
    std::array<int, width * depth> visits{};
    for (int warp = 0; warp < 4; ++warp)
        for (int lane = 0; lane < 32; ++lane)
            for (int half = 0; half < 2; ++half)
                for (int f = 0; f < 2; ++f)
                    for (int j = 0; j < 8; ++j)
                        ++visits.at(input_row(warp, lane, half) * depth + column(lane, f) + j);
    for (auto n : visits) if (n != 1) throw std::runtime_error("Missing or repeated activation");
    for (auto k : {768, 3584}) {
        std::array<int, stages> ring{0, 1, -1};
        for (int i = 0; i < k / depth; ++i) {
            if (i + 2 < k / depth) ring.at(buffer(i + 2)) = i + 2;
            if (ring.at(buffer(i)) != i)
                throw std::runtime_error("Prefetched over the active panel");
        }
    }
}

int main() {
    check_panel();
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
