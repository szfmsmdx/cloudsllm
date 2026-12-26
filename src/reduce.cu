#include "cloudsllm/reduce.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace cloudsllm::reduce {
namespace {
using Seq = unsigned long long;
struct alignas(256) Signals {
    Seq ready[ranks], done[ranks], epoch;
};
static_assert(sizeof(Signals) * max_blocks == prefix);
static_assert(threads == ranks * 32);

__device__ Seq acquire(Seq* flag) {
    Seq value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(flag) : "memory");
    return value;
}

__device__ void release(Seq* flag, Seq value) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(flag), "l"(value) : "memory");
}

__device__ Seq timestamp() {
    Seq t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Only the first eight lanes participate. Each lane publishes to a different
// GPU and waits on a distinct local word. CTA barriers surround this handshake
// so the system-scope release includes the preceding stores of the entire CTA.
// No rank can reuse ready[n] until all ranks posted done[n]; similarly, no rank
// can reuse done[n] until all posted ready[n+1]. Never clear a live flag.
template<bool Done>
__device__ void rendezvous(const Peers& p, Seq& epoch) {
    __syncthreads();
    const int peer = threadIdx.x;
    if (peer < ranks) {
        auto& local = static_cast<Signals*>(p.base[p.rank])[blockIdx.x];
        auto& remote = static_cast<Signals*>(p.base[peer])[blockIdx.x];
        if constexpr (!Done) {
            if (!peer) epoch = ++local.epoch;
            epoch = __shfl_sync(0xff, epoch, 0);
        }
        // CUDA IPC may map the data through different virtual addresses in
        // each process. Include an alias fence on the happens-before path.
        asm volatile("fence.proxy.alias;" ::: "memory");
        release(&(Done ? remote.done : remote.ready)[p.rank], epoch);
        __syncwarp(0xff);
        const Seq start = timestamp();
        auto* flag = &(Done ? local.done : local.ready)[peer];
        for (unsigned polls = 0; acquire(flag) != epoch; ++polls) {
            // A dead peer is fatal. Do not spin forever or let a partial sum
            // escape as a valid result on this rank.
            if ((polls & 1023u) == 1023u && timestamp() - start > 60000000000ULL)
                asm volatile("trap;");
        }
        asm volatile("fence.proxy.alias;" ::: "memory");
    }
    __syncthreads();
}

__device__ uint4* buffer(const Peers& p, int rank) {
    return reinterpret_cast<uint4*>(static_cast<char*>(p.base[rank]) + prefix);
}

// Avoid noncoherent read-only cache loads: the owner of each vector overwrites
// it in place in the peer buffers after loading the eight original vectors.
__device__ uint4 load(uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}

__device__ void store(uint4* ptr, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template<bool BF16>
__device__ uint4 sum(const Peers& peers, int index) {
    uint4 a[ranks], result{};
    #pragma unroll
    for (int r = 0; r < ranks; ++r) a[r] = load(buffer(peers, r) + index);
    #pragma unroll
    for (int j = 0; j < (BF16 ? 8 : 4); ++j) {
        float f[ranks];
        #pragma unroll
        for (int r = 0; r < ranks; ++r) {
            const auto* words = reinterpret_cast<unsigned*>(&a[r]);
            if constexpr (BF16) {
                unsigned short bits = words[j / 2] >> ((j % 2) * 16);
                f[r] = __bfloat162float(__ushort_as_bfloat16(bits));
            } else f[r] = __uint_as_float(words[j]);
        }
        // Fixed absolute-rank tree, independent of the owning rank.
        float left = __fadd_rn(__fadd_rn(f[0], f[1]), __fadd_rn(f[2], f[3]));
        float right = __fadd_rn(__fadd_rn(f[4], f[5]), __fadd_rn(f[6], f[7]));
        float value = __fadd_rn(left, right);
        auto* out = reinterpret_cast<unsigned*>(&result);
        if constexpr (BF16) {
            unsigned bits = __bfloat16_as_ushort(__float2bfloat16_rn(value));
            out[j / 2] |= bits << ((j % 2) * 16);
        } else out[j] = __float_as_uint(value);
    }
    return result;
}

// Contiguous slices may have a nonzero, unaligned storage offset on only
// some ranks. The local copy path can differ; the collective must not.
__device__ uint4 read_local(const char* src) {
    if (!(reinterpret_cast<std::uintptr_t>(src) & 15)) return *reinterpret_cast<const uint4*>(src);
    uint4 value{};
    #pragma unroll
    for (int j = 0; j < 16; ++j) reinterpret_cast<char*>(&value)[j] = src[j];
    return value;
}

__device__ void write_local(char* dst, uint4 v) {
    if (!(reinterpret_cast<std::uintptr_t>(dst) & 15)) *reinterpret_cast<uint4*>(dst) = v;
    else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = reinterpret_cast<char*>(&v)[j];
    }
}

template<bool BF16, bool Direct>
__global__ void all_reduce(const __grid_constant__ Peers p, char* x, int vectors) {
    const int tid = threadIdx.x, rank = p.rank;
    const int first = blockIdx.x * threads + tid, stride = gridDim.x * threads;
    uint4* local = buffer(p, rank);
    for (int i = first; i < vectors; i += stride) store(local + i, read_local(x + i * 16));
    Seq epoch = 0;
    rendezvous<false>(p, epoch);

    if constexpr (Direct) {
        // Small messages: each rank reads seven peers and finishes locally.
        for (int i = first; i < vectors; i += stride)
            write_local(x + i * 16, sum<BF16>(p, i));
    } else {
        // Every 256-vector tile belongs to one CTA on each rank. Within it
        // rank r alone owns stripe [32*r,32*r+32), both for reading all
        // inputs and broadcasting the result back over those same bytes.
        const int owner = blockIdx.x * threads + (tid / 32) * stride + rank * 32 + tid % 32;
        for (int i = owner; i < vectors; i += stride * ranks) {
            uint4 reduced = sum<BF16>(p, i);
            #pragma unroll
            for (int r = 0; r < ranks; ++r)
                store(buffer(p, (r + rank) % ranks) + i, reduced);
        }
    }
    rendezvous<true>(p, epoch);
    if constexpr (!Direct) {
        for (int i = first; i < vectors; i += stride) write_local(x + i * 16, load(local + i));
    }
}
}  // namespace

cudaError_t launch(Peers peers, void* x, std::size_t bytes, bool bf16, cudaStream_t stream) {
    if (!x || !bytes || bytes > max_capacity || bytes % 16 || peers.rank < 0 || peers.rank >= ranks)
        return cudaErrorInvalidValue;
    int vectors = int(bytes / 16);
    int blocks = (vectors + threads - 1) / threads;
    if (blocks > max_blocks) blocks = max_blocks;
    bool direct = bytes <= (256u << 10);
    const void* fn = bf16
        ? (direct ? (const void*)all_reduce<true, true> : (const void*)all_reduce<true, false>)
        : (direct ? (const void*)all_reduce<false, true> : (const void*)all_reduce<false, false>);
    void* args[] = {&peers, &x, &vectors};
    // A normal launch does not guarantee all CTA IDs can make progress.
    // At most one CTA per SM on the supported target, cooperative residency.
    return cudaLaunchCooperativeKernel(fn, blocks, threads, args, 0, stream);
}
}  // namespace cloudsllm::reduce
