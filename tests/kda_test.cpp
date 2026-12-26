#include "cloudsllm/kda.hpp"

#include <array>
#include <cmath>
#include <random>
#include <stdexcept>

namespace {
using namespace cloudsllm::kda;
using namespace cloudsllm::kda::reference;

void check(bool ok) {
    if (!ok) throw std::runtime_error("KDA recurrence or rollback mismatch");
}

void scalar_case() {
    // One active row, one active column. Nonzero memory distinguishes the
    // pre-decay and post-decay residual and both output read conventions.
    Weights w{};
    w.norm.fill(1);
    w.conv[0][0][3] = w.conv[1][0][3] = w.conv[2][1][3] = 1;
    w.conv[2][1][0] = 2;
    Input x{};
    x.qkv[0][0] = x.qkv[1][0] = 1;
    x.qkv[2][1] = -1;
    State s{};
    s.history[0][2][1] = 1;
    s.memory[1][0] = 2;
    s.memory[2][3] = 7;
    const auto y = step(w, x, s);
    const double v = 1 / (1 + std::exp(-1.0));
    const double k = v / std::sqrt(v * v + 1e-6);
    const double prev = 2 * std::exp(-2.5);
    const double next = prev + 0.5 * (v - prev * k) * k;
    const double value = next * k / std::sqrt(128.);
    const double gated = value * 0.5 / std::sqrt(value * value / 128. + 1e-5);
    check(std::abs(next - s.memory[1][0]) < 1e-6);
    check(std::abs(s.memory[2][3] - 7 * std::exp(-2.5)) < 1e-6);
    check(std::abs(y[1] - gated) < 2e-6 && y[0] == 0 && y[2] == 0);
    check(s.history[2] == x.qkv);
}

void prefix_case() {
    std::mt19937 generator(223);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    auto fill = [&](auto& vector) {
        for (auto& v : vector) v = sample(generator);
    };
    Weights w{};
    w.a_log = 0.6f;
    fill(w.dt_bias);
    fill(w.norm);
    for (auto& branch : w.conv)
        for (auto& channel : branch) fill(channel);
    std::array<Input, 9> sequence{};
    for (auto& x : sequence) {
        for (auto& p : x.qkv) fill(p);
        fill(x.gate);
        fill(x.forget);
        x.beta = sample(generator);
    }
    std::array<Vector, 9> all{};
    State complete{};
    prefill(w, sequence, complete, all);
    State initial{};
    for (int i = 0; i < 4; ++i) check(step(w, sequence[i], initial) == all[i]);
    const auto trial = std::span(sequence).last<verify_width>();
    std::array<Vector, verify_width> out{};
    for (int keep = 0; keep <= verify_width; ++keep) {
        auto accepted = initial;
        verify(w, trial, accepted, out, keep);
        for (int i = 0; i < verify_width; ++i) check(out[i] == all[i + 4]);
        auto replay = initial;
        for (int i = 0; i < keep; ++i) step(w, trial[i], replay);
        check(accepted == replay);
        if (keep == verify_width) check(accepted == complete);
        check(step(w, sequence[1], accepted) == step(w, sequence[1], replay));
        check(accepted == replay);
    }
    State unchanged = initial;
    try {
        verify(w, trial, unchanged, out, verify_width + 1);
    } catch (const std::invalid_argument&) {
        check(unchanged == initial);
        return;
    }
    throw std::runtime_error("Invalid prefix accepted");
}
}  // namespace

int main() {
    scalar_case();
    prefix_case();
}
