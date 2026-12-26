#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace cloudsllm::kda {

inline constexpr int dim = 128;
inline constexpr int global_heads = 96;
inline constexpr int local_heads = global_heads / 8;
inline constexpr int verify_width = 5;  // Current token and four candidates.
inline constexpr float gate_lower_bound = -5.f;
inline constexpr float l2_eps = 1e-6f;
inline constexpr float rms_eps = 1e-5f;

namespace reference {

// One head, after the input projections and before the row-parallel o_proj.
// Pure FP32 oracle: no BF16 rounding at the conv and output norm boundaries.
using Vector = std::array<float, dim>;
using QKV = std::array<Vector, 3>;
struct Input {
    QKV qkv;
    Vector forget;  // f_b(f_a(x))
    Vector gate;    // g_proj(x)
    float beta;     // b_proj(x), before sigmoid
};
struct Weights {
    std::array<std::array<std::array<float, 4>, dim>, 3> conv;
    Vector dt_bias;
    Vector norm;
    float a_log;
};
struct State {
    std::array<Vector, dim> memory{};  // [value, key], as in FlashKDA
    std::array<QKV, 3> history{};      // oldest to newest, before convolution
    bool operator==(const State&) const = default;
};

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

inline float square_sum(const Vector& x) {
    float sum = 0;
    for (float a : x) sum += a * a;
    return sum;
}

// Decay the columns before computing the prediction. The residual writes a
// rank-one update. The query reads the new state, including this token.
inline Vector step(const Weights& w, const Input& x, State& state) {
    QKV activations{};
    for (int p = 0; p < 3; ++p) {
        for (int i = 0; i < dim; ++i) {
            const auto& taps = w.conv[p][i];
            float sum = 0;
            for (int t = 0; t < 3; ++t) sum += taps[t] * state.history[t][p][i];
            sum += taps[3] * x.qkv[p][i];
            activations[p][i] = sum * sigmoid(sum);
        }
    }
    state.history[0] = state.history[1];
    state.history[1] = state.history[2];
    state.history[2] = x.qkv;

    auto& [q, k, v] = activations;
    const float q_scale = 1.f / std::sqrt(dim * (square_sum(q) + l2_eps));
    const float k_scale = 1.f / std::sqrt(square_sum(k) + l2_eps);
    const float beta = sigmoid(x.beta);
    const float a = std::exp(w.a_log);
    Vector decay{}, output{};
    for (int i = 0; i < dim; ++i) {
        q[i] *= q_scale;
        k[i] *= k_scale;
        decay[i] = std::exp(gate_lower_bound * sigmoid(a * (x.forget[i] + w.dt_bias[i])));
    }
    for (int j = 0; j < dim; ++j) {
        auto& row = state.memory[j];
        float prediction = 0;
        for (int i = 0; i < dim; ++i) {
            row[i] *= decay[i];
            prediction += row[i] * k[i];
        }
        const float update = beta * (v[j] - prediction);
        for (int i = 0; i < dim; ++i) {
            row[i] += update * k[i];
            output[j] += row[i] * q[i];
        }
    }
    const float inv_rms = 1.f / std::sqrt(square_sum(output) / dim + rms_eps);
    for (int i = 0; i < dim; ++i)
        output[i] *= inv_rms * w.norm[i] * sigmoid(x.gate[i]);
    return output;
}

inline void prefill(const Weights& w, std::span<const Input> x, State& state,
                    std::span<Vector> output) {
    if (x.size() != output.size()) throw std::invalid_argument("KDA output count");
    for (std::size_t t = 0; t < x.size(); ++t) output[t] = step(w, x[t], state);
}

// Oracle for testing prefix acceptance. GPU verification stores compact
// updates instead of copying a full state or recomputing any output.
inline void verify(const Weights& w, std::span<const Input> x, State& state,
                   std::span<Vector> output, std::size_t keep) {
    if (x.empty() || x.size() > verify_width || keep > x.size() || output.size() != x.size())
        throw std::invalid_argument("KDA verification width or prefix");
    prefill(w, x.first(keep), state, output.first(keep));
    State scratch = state;
    prefill(w, x.subspan(keep), scratch, output.subspan(keep));
}

}  // namespace reference
}  // namespace cloudsllm::kda
