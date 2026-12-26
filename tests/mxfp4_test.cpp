#include "cloudsllm/mxfp4.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace {
void check(bool condition) {
    if (!condition) throw std::runtime_error("MXFP4 reference mismatch");
}
template<class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid_argument");
}
}  // namespace

int main() {
    using cloudsllm::reference::mxfp4_linear;
    // Two output channels, each with two 32-value scale groups.
    std::array<float, 64> x{};
    std::array<float, 2> y{};
    std::array<std::uint8_t, 64> w{};
    const std::array<std::uint8_t, 4> scales{127, 128, 126, 127};
    const std::array<float, 16> codes{
        0, .5, 1, 1.5, 2, 3, 4, 6, -0.f, -.5, -1, -1.5, -2, -3, -4, -6,
    };
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = (2 * i % 16) | ((2 * i + 1) % 16 << 4);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = 1;
        mxfp4_linear(w, scales, x, y);
        check(y[0] == codes[i % 16] * (i < 32 ? 1 : 2));
        check(y[1] == codes[i % 16] * (i < 32 ? 0.5f : 1));
        x[i] = 0;
    }
    x.fill(1);
    w.fill(0x21);
    mxfp4_linear(w, scales, x, y);
    check(y[0] == 72 && y[1] == 36);
    rejects([&] { mxfp4_linear(w, scales, std::span(x).first(63), y); });
    rejects([&] { mxfp4_linear(w, std::span(scales).first(3), x, y); });
    rejects([&] { mxfp4_linear(std::span(w).first(63), scales, x, y); });
    rejects([&] { mxfp4_linear(w, scales, {}, y); });
    auto malformed = scales;
    malformed[0] = 255;
    rejects([&] { mxfp4_linear(w, malformed, x, y); });
    auto tiny = scales;
    tiny[0] = 0;
    x.fill(0);
    x[1] = 1;
    mxfp4_linear(w, tiny, x, y);
    check(y[0] == std::ldexp(1.f, -127));
}
