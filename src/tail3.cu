#include "cloudsllm/residual3.cuh"

namespace cloudsllm::residual3 {
namespace {
// Blocks rendezvous by block index. 16 norm CTAs form a collective
// entry; eight final CTAs form a separate exit. DSA has a private slot.
// The counter and the signal are both monotonically incremented by eight.
struct State {
    unsigned *signal;       // local symmetric words, zeroed once
    unsigned *mc_signal;    // their multicast alias
    unsigned *counter;      // per-rank, private

};
__device__ __forceinline__ void sync(State s) {
    __syncthreads();
    if(threadIdx.x==0) {
        const unsigned pos=blockIdx.x*32;
        unsigned next=s.counter[blockIdx.x]+8u;
        s.counter[blockIdx.x]=next;
        asm volatile("multimem.red.release.sys.global.add.u32 [%0],1;"::"l"(s.mc_signal+pos):"memory");
        // Signal via multicast, poll the same counter via its unicast alias.
        asm volatile("fence.proxy.alias;":::"memory");
        auto start=clock64();
        unsigned got;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(got):"l"(s.signal+pos):"memory");
            if(clock64()-start>4000000000ull) {
                // Never publish partial results after a peer timeout.
                asm volatile("trap;");
            }
        } while(int(got-next)<0);
        asm volatile("fence.proxy.alias;":::"memory");
    }
    __syncthreads();
}


State gate(Arena a,int slot) {
    auto flags = reinterpret_cast<unsigned*>(a.local+a.signal_offset());
    auto remote = reinterpret_cast<unsigned*>(a.multicast+a.signal_offset());
    return {flags+slot*32,remote+slot*32,flags+32*32+slot};
}

__global__ void rendezvous(State g) {
    asm volatile("fence.proxy.alias;":::"memory");
    sync(g);
}

// Layout is [whole MxD latent, whole MxH shared], exactly the SG landing
// layout. A rank contributes its own M/8 rows of each operand to the tail.
__device__ __forceinline__ uint4 sum8(const uint4* p){
    uint4 v;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
    return v;
}

using B2=__nv_bfloat162;

__device__ __forceinline__ B2 decode(unsigned u){return *reinterpret_cast<B2*>(&u);}
__device__ __forceinline__ unsigned encode(B2 v){return *reinterpret_cast<unsigned*>(&v);}


// Only the local rows participate. Each lane owns 8 elements; reduce 14
// warp partials in order, matching K3 pull_norm instead of the Cloud tree.
template<int U>
__global__ void rs_norm(State gate,const uint4* __restrict__ ptr,
                        const uint4* __restrict__ gamma,uint4* __restrict__ dst,int rows,int rank) {
    sync(gate);
    __shared__ float smem[2][U][14];
    int t=threadIdx.x;
    uint4 wg=gamma[t];
    int parity=0;
    for(int first=blockIdx.x*U;first<rows;first+=gridDim.x*U){
        uint4 x[U];
        #pragma unroll
        for(int j=0;j<U;j++)
            x[j]=sum8(ptr+((rank*rows+first+j)*448+t));
        #pragma unroll
        for(int j=0;j<U;j++){
            float ss=0.f;
            #pragma unroll
            for(int i=0;i<4;i++){
                float2 v=__bfloat1622float2(decode(reinterpret_cast<unsigned*>(&x[j])[i]));
                ss+=v.x*v.x+v.y*v.y;
            }
            #pragma unroll
            for(int d=16;d;d>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d);
            if((t&31)==0)smem[parity][j][t>>5]=ss;
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<U;j++){
            float ss=0.f;
            #pragma unroll
            for(int i=0;i<14;i++)ss+=smem[parity][j][i];
            float scale=rsqrtf(ss/3584+1.e-5f);
            #pragma unroll
            for(int i=0;i<4;i++){
                auto& piece=reinterpret_cast<unsigned*>(&x[j])[i];
                float2 v=__bfloat1622float2(decode(piece));
                float2 g=__bfloat1622float2(decode(reinterpret_cast<unsigned*>(&wg)[i]));
                piece=encode(__floats2bfloat162_rn(v.x*scale*g.x,v.y*scale*g.y));
            }
            dst[(first+j)*448+t]=x[j];
        }
        parity^=1;
    }
    asm volatile("fence.proxy.alias;":::"memory");
}


template<int U>
__global__ void shared_ag(State gate,const uint4* __restrict__ p,
                          const uint4* __restrict__ z,uint4* __restrict__ dst,
                          const uint4* __restrict__ mc,int n,int rank){
    int step=blockDim.x*gridDim.x;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=step*U){
        uint4 vals[U],x[U],prefix[U];
        #pragma unroll
        for(int k=0;k<U;k++){
            int off=i+k*step;
            if(off<n)vals[k]=sum8(mc+off);
        }
        #pragma unroll
        for(int k=0;k<U;k++){
            int off=i+k*step;
            if(off<n){
                x[k]=p[off];
                prefix[k]=z[off];
            }
        }
        #pragma unroll
        for(int k=0;k<U;k++)if(i+k*step<n){
            #define ADD(field) encode(__hadd2(__hadd2(decode(x[k].field),decode(vals[k].field)),decode(prefix[k].field)))
            uint4 v=make_uint4(ADD(x),ADD(y),ADD(z),ADD(w));
            #undef ADD
            asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};"
                         ::"l"(dst+rank*n+i+k*step),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
        }
    }
    asm volatile("fence.proxy.alias;":::"memory");
    sync(gate);
}
}  // namespace

cudaError_t fence(Arena a,cudaStream_t s) {
    rendezvous<<<1,32,0,s>>>(gate(a,24));
    return cudaGetLastError();
}

cudaError_t norm(Arena a,const bf* gamma,bf* dst,int rows,int rank,cudaStream_t s) {
    if(!a.supports(rows) || unsigned(rank)>=8u)return cudaErrorInvalidValue;
    rs_norm<2><<<16,448,0,s>>>(gate(a,0),
        reinterpret_cast<const uint4*>(a.multicast),reinterpret_cast<const uint4*>(gamma),
        reinterpret_cast<uint4*>(dst),rows/8,rank);
    return cudaGetLastError();
}

cudaError_t finish(Arena a,const bf* shard,const bf* prefix,int rows,int rank,cudaStream_t s) {
    if(!a.supports(rows) || unsigned(rank)>=8u)return cudaErrorInvalidValue;
    const int n=rows/8*hidden/8;
    shared_ag<8><<<8,512,0,s>>>(gate(a,16),
        reinterpret_cast<const uint4*>(shard),reinterpret_cast<const uint4*>(prefix)+rank*n,
        reinterpret_cast<uint4*>(a.multicast+a.output_offset()),
        reinterpret_cast<const uint4*>(a.multicast+rows*latent)+rank*n,n,rank);
    return cudaGetLastError();
}
}  // namespace cloudsllm::residual3
