// Synthetic full-size routed-expert benchmark. See docs/moe.md.
#include "cloudsllm/moe.cuh"
#include "cloudsllm/mxfp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace cloudsllm::moe;
using bf16 = __nv_bfloat16;
using byte = std::uint8_t;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Buffer {
    T* ptr;
    explicit Buffer(std::size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

template<class T>
std::vector<T> download(const T* src, std::size_t n) {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

// Generate all 896 experts directly in HBM, outside the timed region.
__global__ void initialize(unsigned* data, std::size_t words, bool is_scale) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += blockDim.x * gridDim.x) {
        unsigned z = unsigned(i) + 137;
        z ^= z >> 16;
        z *= 0x7feb352du;
        z ^= z >> 15;
        z *= 0x846ca68bu;
        z ^= z >> 16;
        data[i] = is_scale ? 0x77777777u + (z & 0x03030303u) : z;
    }
}

float cpu_dot(const Arguments& args, std::size_t offset, const std::vector<float>& x) {
    auto bytes = download(args.packed + offset / 2, x.size() / 2);
    auto scales = download(args.scales + offset / 32, x.size() / 32);
    float y;
    cloudsllm::reference::mxfp4_linear(bytes, scales, x, std::span<float>(&y, 1));
    return y;
}

void near(float actual, float expected, float tolerance, const char* stage) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(stage) + " mismatch " + std::to_string(actual) +
                                 " vs " + std::to_string(expected));
}

// Check individual stages against a double-accumulating host oracle, including
// first and last routes. W2 receives the actual post-SiTU BF16 intermediate.
void validate(const Arguments& a, int tokens, const std::vector<bf16>& x,
              const std::vector<int>& ids, const std::vector<float>& routing,
              const std::vector<float>& y) {
    auto act = download(a.activated, tokens * topk * intermediate);
    auto proj = download(a.projected, tokens * topk * hidden);
    for (int r : {0, tokens * topk / 2, tokens * topk - 1}) {
        std::size_t base = per_expert * ids[r];
        const auto* input = x.data() + (r / topk) * hidden;
        const auto* middle = act.data() + r * intermediate;
        std::vector<float> in(input, input + hidden), post(middle, middle + intermediate);
        for (int row : {0, intermediate / 2, intermediate - 1}) {
            float gate = cpu_dot(a, base + row * hidden, in);
            float up = cpu_dot(a, base + 2 * elements + row * hidden, in);
            float ref = 100.f * std::tanh(gate / 4.f) * std::tanh(up / 25.f) / (1.f + std::exp(-gate));
            near(post[row], ref, .008f * std::abs(ref) + 1e-6f, "W1/W3 SiTU");
        }
        for (int row : {0, hidden / 2, hidden - 1}) {
            float ref = cpu_dot(a, base + elements + row * intermediate, post);
            near(proj[r * hidden + row], ref, 2e-5f * (1.f + std::abs(ref)), "W2");
        }
    }
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < hidden; ++j) {
            double sum = 0;
            for (int k = 0; k < topk; ++k) {
                int route = t * topk + k;
                sum += double(proj[route * hidden + j]) * routing[route];
            }
            near(y[t * hidden + j], float(sum), 2e-5f * (1.f + std::abs(sum)), "top16");
        }
    }
}

template<class F>
float elapsed_ms(F launch) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    check(cudaEventRecord(start));
    launch();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    return ms;
}

float median(std::vector<float> samples) {
    std::sort(samples.begin(), samples.end());
    return .5f * (samples[samples.size()/2] + samples[(samples.size()-1)/2]);
}

int benchmark(int batch, int width, int iters) {
    if (batch < 1 || batch > 48 || (width != 1 && width != 5) || iters < 1 || iters > 1000)
        throw std::invalid_argument("Expected batch 1..48, width 1 or 5, iterations 1..1000");
    const int tokens = batch * width, routes = tokens * topk;
    Buffer<byte> packed(experts * per_expert / 2), scales(experts * per_expert / 32);
    Buffer<int> device_ids(routes), device_order(routes);
    Buffer<bf16> device_x(tokens * hidden), act(routes * intermediate);
    Buffer<float> device_routing(routes), proj(routes * hidden), out(tokens * hidden);
    Buffer<RoutingPlan> plan(1);
    initialize<<<4096, 256>>>(reinterpret_cast<unsigned*>(packed.ptr), experts * per_expert / 8, false);
    check(cudaGetLastError());
    initialize<<<4096, 256>>>(reinterpret_cast<unsigned*>(scales.ptr), experts * per_expert / 128, true);
    check(cudaGetLastError());

    std::mt19937 rng(17);
    std::vector<bf16> x(tokens * hidden);
    for (auto& v : x) v = __float2bfloat16_rn((int(rng() % 255) - 127) / 128.f);
    std::vector<int> ids(routes), order(routes), pool(experts), counts(experts);
    std::vector<float> routing(routes);
    std::iota(pool.begin(), pool.end(), 0);
    std::iota(order.begin(), order.end(), 0);
    for (int t = 0; t < tokens; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < topk; ++k) {
            ids[t * topk + k] = pool[k];
            counts[pool[k]]++;
            routing[t * topk + k] = float(topk - k) / (topk * (topk + 1) / 2);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
    const int active = experts - std::count(counts.begin(), counts.end(), 0);
    device_x.upload(x);
    device_ids.upload(ids);
    device_order.upload(order);
    device_routing.upload(routing);
    Arguments args{packed.ptr, scales.ptr, device_x.ptr, device_ids.ptr, device_routing.ptr,
                   device_order.ptr, act.ptr, proj.ptr, out.ptr};
    auto scalar = [&] { check(run_scalar(args, tokens)); };
    auto fast = [&] { check(run(args, tokens)); };
    auto mma = [&] { check(run_grouped(args, tokens, experts, plan.ptr)); };
    scalar();
    auto ref = download(out.ptr, tokens * hidden);
    fast();
    auto y = download(out.ptr, tokens * hidden);
    validate(args, tokens, x, ids, routing, y);
    mma();
    auto z = download(out.ptr, tokens * hidden);
    validate(args, tokens, x, ids, routing, z);
    double vector_err = 0, mma_err = 0, norm = 0, max_abs = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double d1 = double(y[i]) - ref[i], d2 = double(z[i]) - ref[i];
        vector_err += d1 * d1;
        mma_err += d2 * d2;
        norm += double(ref[i]) * ref[i];
        max_abs = std::max({max_abs, std::abs(d1), std::abs(d2)});
    }
    const double vector_l2 = std::sqrt(vector_err / norm), mma_l2 = std::sqrt(mma_err / norm);
    if (!(vector_l2 <= 3e-4 && mma_l2 <= 3e-4 && max_abs <= .01))
        throw std::runtime_error("Scalar comparison failed, vector L2 " + std::to_string(vector_l2)
                                 + ", MMA L2 " + std::to_string(mma_l2)
                                 + ", max error " + std::to_string(max_abs));

    std::vector<float> control, candidate, tensor;
    for (int i = 0; i < iters; ++i) {
        if (i % 2 == 0) control.push_back(elapsed_ms(scalar));
        candidate.push_back(elapsed_ms(fast));
        tensor.push_back(elapsed_ms(mma));
        if (i % 2 != 0) control.push_back(elapsed_ms(scalar));
    }
    const float slow = median(control), quick = median(candidate), fused = median(tensor);
    // Count packed words and scales once per distinct expert. This is a
    // normalized payload rate, not a hardware counter for HBM transactions.
    const double payload = active * per_expert * (0.5 + 1.0/32) / 1e9;
    std::printf("batch=%d width=%d routes=%d active=%d iterations=%d vector_l2=%.5g mma_l2=%.5g max_abs=%.5g "
                "scalar_ms=%.5f vector_ms=%.5f mma_ms=%.5f speedup=%.3f "
                "scalar_unique_TBps=%.3f vector_unique_TBps=%.3f mma_unique_TBps=%.3f\n",
                batch, width, routes, active, iters, vector_l2, mma_l2, max_abs, slow, quick,
                fused, slow / fused, payload / slow, payload / quick, payload / fused);
    return 0;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc > 4) throw std::invalid_argument("usage: moe_bench [batch [width [iterations]]]");
    return benchmark(argc > 1 ? std::stoi(argv[1]) : 1,
                     argc > 2 ? std::stoi(argv[2]) : 5,
                     argc > 3 ? std::stoi(argv[3]) : 5);
} catch (const std::exception& e) {
    std::fprintf(stderr, "moe_bench: %s\n", e.what());
    return 1;
}
