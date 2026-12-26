#include "cloudsllm/nucleus.cuh"

#include <cub/block/block_scan.cuh>
#include <cstdint>

namespace cloudsllm::nucleus {
namespace {

using Mass = unsigned long long;
constexpr int max_vocab = 163840;
constexpr int threads = 256, tile = 4096;
constexpr int first_bins = 1024;
constexpr unsigned base = (127u - 22u) << 23;
constexpr Mass scale = 1ULL << 48;
// Match sorted.cumsum(-1) >= 0.95 on FP32 probabilities, with a single
// correctly rounded cumulative sum. 0.95f has an odd final significand bit.
// The midpoint to its predecessor (half an ulp below) rounds down, so the
// first accepted Q48 mass lies one integer step above that midpoint.
constexpr Mass target = static_cast<Mass>(0.95f * scale) - (scale >> 25) + 1;

// For this vocabulary, all probabilities below 2^-22 together contribute at
// most 163840 * 2^-22 = 0.0390625. Larger values alone exceed 95% of a valid
// softmax. Their FP32 binary significands fit exactly in Q48. A descending
// radix selection thus needs only 28 key bits and exact integer mass sums.
// The cutoff is inclusive: the caller retains every tied probability.
struct alignas(16) Cursor {
    Mass needed;
    unsigned prefix;
};

// One block per row tile. Aggregate equal digits across a warp before
// atomically adding to shared memory. Both 32-bit reductions fit since the
// low half is 24 bits and the total probability of a row is approximately 1.
template<int Shift, int Bins>
__global__ void histogram(const float* p, int vocab, const Cursor* cursor, Mass* hist) {
    __shared__ Mass bins[Bins];
    const int row = blockIdx.y, tid = threadIdx.x;
    const int start = blockIdx.x * tile;
    constexpr int bits = Bins == first_bins ? 10 : 9;
    const unsigned prefix = Shift == 18 ? 0 : cursor[row].prefix;
    #pragma unroll
    for (int j = tid; j < Bins; j += threads) bins[j] = 0;
    __syncthreads();
    #pragma unroll 4
    for (int j = 0; j < tile; j += threads) {
        const int col = start + j + tid;
        const float prob = col < vocab ? p[row * vocab + col] : 0;
        const unsigned key = __float_as_uint(prob) - base;
        const bool keep = prob >= 0x1p-22f && prob <= 1.f && (key >> (Shift + bits)) == prefix;
        const unsigned active = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const unsigned digit = (key >> Shift) & (Bins - 1);
            const unsigned group = __match_any_sync(active, digit);
            const Mass mass = __float2ull_rn(prob * 0x1p48f);
            const unsigned lo = __reduce_add_sync(group, unsigned(mass) & 0xffffffu);
            const unsigned hi = __reduce_add_sync(group, unsigned(mass >> 24));
            if ((tid & 31) == __ffs(group) - 1)
                atomicAdd(bins + digit, (Mass(hi) << 24) + lo);
        }
    }
    __syncthreads();
    auto out = hist + (row * gridDim.x + blockIdx.x) * Bins;
    #pragma unroll
    for (int j = tid; j < Bins; j += threads) out[j] = bins[j];
}

// Scan from the highest digit down. The unique bin whose closed cumulative
// upper endpoint reaches the remaining target determines the next prefix.
template<int Shift, int Bins>
__global__ void refine(const Mass* hist, int tiles, Cursor* cursor, float* cutoff) {
    using Scan = cub::BlockScan<Mass, Bins / 2>;
    __shared__ typename Scan::TempStorage storage;
    constexpr int bits = Bins == first_bins ? 10 : 9;
    const int row = blockIdx.x;
    const int digit = Bins - 1 - threadIdx.x * 2;
    const Cursor old = Shift == 18 ? Cursor{target, 0} : cursor[row];
    const Mass* src = hist + row * tiles * Bins;
    Mass high = 0, low = 0;
    #pragma unroll 4
    for (int t = 0; t < tiles; ++t) {
        high += src[t * Bins + digit];
        low += src[t * Bins + digit - 1];
    }
    Mass above;
    Scan(storage).ExclusiveSum(high + low, above);
    // No thread overwrites the cursor until all have consumed its old value.
    __syncthreads();
    if (above < old.needed && old.needed <= above + high + low) {
        const bool second = old.needed > above + high;
        const unsigned prefix = (old.prefix << bits) | unsigned(digit - int(second));
        if constexpr (Shift == 0) {
            cutoff[row] = __uint_as_float(prefix + base);
        } else {
            cursor[row] = {old.needed - above - (second ? high : 0), prefix};
        }
    }
}

template<int Shift, int Bins>
cudaError_t pass(const float* p, float* cutoff, int rows, int vocab, int tiles,
                 Cursor* cursor, Mass* hist, cudaStream_t stream) {
    histogram<Shift, Bins><<<dim3(tiles, rows), threads, 0, stream>>>(p, vocab, cursor, hist);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    refine<Shift, Bins><<<rows, Bins / 2, 0, stream>>>(hist, tiles, cursor, cutoff);
    return cudaGetLastError();
}

}  // namespace

extern "C" std::size_t cloudsllm_nucleus_workspace(int rows, int vocab) {
    if (rows < 1 || rows > 240 || vocab < 1 || vocab > max_vocab) return 0;
    const int tiles = (vocab + tile - 1) / tile;
    return rows * (sizeof(Cursor) + tiles * first_bins * sizeof(Mass));
}

extern "C" cudaError_t cloudsllm_nucleus_cutoff(
    const float* probabilities, float* cutoff, int rows, int vocab,
    void* workspace, std::size_t bytes, cudaStream_t stream) {
    const auto required = cloudsllm_nucleus_workspace(rows, vocab);
    if (!required || !probabilities || !cutoff || !workspace || bytes < required ||
        (reinterpret_cast<std::uintptr_t>(workspace) & 15)) return cudaErrorInvalidValue;
    auto* cursor = static_cast<Cursor*>(workspace);
    auto* hist = reinterpret_cast<Mass*>(cursor + rows);
    auto error = cudaMemsetAsync(workspace, 0, rows * sizeof(Cursor), stream);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(cutoff, 0, rows * sizeof(float), stream);
    if (error != cudaSuccess) return error;
    const int tiles = (vocab + tile - 1) / tile;
    error = pass<18, first_bins>(probabilities, cutoff, rows, vocab, tiles, cursor, hist, stream);
    if (error != cudaSuccess) return error;
    error = pass<9, 512>(probabilities, cutoff, rows, vocab, tiles, cursor, hist, stream);
    if (error != cudaSuccess) return error;
    return pass<0, 512>(probabilities, cutoff, rows, vocab, tiles, cursor, hist, stream);
}

}  // namespace cloudsllm::nucleus
