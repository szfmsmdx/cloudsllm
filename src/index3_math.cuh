#pragma once
#include "cloudsllm/dcp.cuh"
#include <math_constants.h>

// SM103a, 128 keys x 128 query heads x 128 E4M3 features. Descriptors use
// the 128-byte SWIZZLE layout from the PTX ISA tcgen05 matrix descriptors.
namespace cloudsllm::dcp::fp3 {
using u64=unsigned long long;
constexpr int tile=128, tile_bytes=tile*128;

__device__ __forceinline__ unsigned sm(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void init(unsigned bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");
}
__device__ __forceinline__ void wait(unsigned bar,unsigned phase) {
    int ok;
    // Fail the CUDA job instead of pinning eight GPUs on a bad phase.
    // Normal producer/consumer handoffs finish on their first try_wait.
    unsigned tries=0;
    do {
        asm volatile("{ .reg .pred done;\n"
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done,[%1],%2,100000;\n"
                     "selp.b32 %0,1,0,done; }":"=r"(ok):"r"(bar),"r"(phase):"memory");
        if(!ok && ++tries==16384) __trap();
    } while(!ok);
}
__device__ __forceinline__ void arrive(unsigned bar,int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"
                 ::"r"(bar),"r"(bytes):"memory");
}
__device__ __forceinline__ void after_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;":::"memory");
}
__device__ __forceinline__ void before_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;":::"memory");
}
__device__ __forceinline__ u64 descriptor(unsigned base) {
    // 8 rows * 128 bytes stride; offset measured in 16-byte vectors.
    return (2ull<<61) | (1ull<<46) | (64ull<<32) | (base>>4);
}
__device__ __forceinline__ void multiply(unsigned dest, unsigned a, unsigned b, unsigned done) {
    constexpr unsigned shape=(8u<<24)|(16u<<17)|(1u<<4);
    #pragma unroll
    for(int part=0;part<4;++part) {
        unsigned off=part*32;
        asm volatile("{ .reg .pred add;\n"
                     "setp.ne.u32 add,%4,0;\n"
                     "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5,%5,%5,%5}, add; }"
                     ::"r"(dest),"l"(descriptor(a+off)),"l"(descriptor(b+off)),
                       "r"(shape),"r"(part),"r"(0):"memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 ::"r"(done):"memory");
}
__device__ __forceinline__ void issue32(unsigned addr,float (&v)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 :"=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
                  "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),"=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15]),
                  "=f"(v[16]),"=f"(v[17]),"=f"(v[18]),"=f"(v[19]),"=f"(v[20]),"=f"(v[21]),"=f"(v[22]),"=f"(v[23]),
                  "=f"(v[24]),"=f"(v[25]),"=f"(v[26]),"=f"(v[27]),"=f"(v[28]),"=f"(v[29]),"=f"(v[30]),"=f"(v[31])
                 :"r"(addr):"memory");
}
__device__ __forceinline__ void wait32() {
    asm volatile("tcgen05.wait::ld.sync.aligned;":::"memory");
}
__device__ __forceinline__ void init_readers(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(bar),"r"(count):"memory");
}
__device__ __forceinline__ void release_warp(unsigned bar) {
    before_sync();
    __syncwarp();
    if(!(threadIdx.x&31))
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"::"r"(bar):"memory");
}
} // namespace cloudsllm::dcp::fp3
