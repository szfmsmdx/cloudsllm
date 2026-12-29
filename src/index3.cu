#include "index3.cuh"
#include "index3_math.cuh"
#include <cuda_fp8.h>
#include <cuda.h>

// All ranks observe the same lengths and page table. One CTA quantizes
// sixteen 128-wide rows. Each rank fetches only its own cache pages.
namespace cloudsllm::dcp {
namespace fp3 {
struct alignas(16) B8 { bf v[8]; };
struct alignas(8) E8 { __nv_fp8x4_e4m3 lo,hi; };
static_assert(sizeof(E8)==8 && index3_bytes*tile==tile_bytes+512);

__device__ __forceinline__ void publish(uint4* p,uint4 x) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};"
                 ::"l"(p),"r"(x.x),"r"(x.y),"r"(x.z),"r"(x.w):"memory");
}

template<bool MC,bool Flat=false>
__global__ void pack(Layout map,const B8* q,const bf* gates,const B8* index,
                     E8* q8,float* w,uint8_t* k8) {
    int row=blockIdx.x*16+threadIdx.x/16, lane=threadIdx.x%16;
    int qrows=(map.steps/ranks)*num_heads;
    bool query=row<qrows;
    int local=row-qrows;
    B8 in{};
    if (query) in=q[row*16+lane];
    else if (local*ranks+map.rank<map.lengths[0]+map.steps) {
        int page=map.pages[local/8];
        if (page<0 || page>=map.rows/8) __trap();
        in=index[(page*8+(local%8))*16+lane];
    }
    float f[8], peak=1.e-4f;
    #pragma unroll
    for(int j=0;j<8;++j) {
        f[j]=float(in.v[j]);
        peak=fmaxf(peak,fabsf(f[j]));
    }
    // map.local_span, qrows and rank boundaries are aligned to 128 rows;
    // every warp executes the same branch, including on empty pages.
    #pragma unroll
    for(int d=8;d;d>>=1)
        peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,d,16));
    float scale;
    if(query) {
        // Per-head UE8M0. Preserve the BF16 rounding point of the gate.
        auto bits=__float_as_uint(peak*(1.f/448.f));
        scale=__uint_as_float((bits+0x007fffffu)&0xff800000u);
        if(!lane) {
            float a=float(__float2bfloat16_rn(float(gates[row])*0.17677669529663688f));
            w[row]=(a*scale)*0.08838834764831844f;
        }
    } else scale=peak/448.f;
    float inv=1.f/scale;
    #pragma unroll
    for(int j=0;j<8;++j)f[j]*=inv;
    E8 v{__nv_fp8x4_e4m3(make_float4(f[0],f[1],f[2],f[3])),
         __nv_fp8x4_e4m3(make_float4(f[4],f[5],f[6],f[7]))};
    if(query) {
        q8[row*16+lane]=v;
        return;
    }
    // K panel: [rank][tile][128x128 bytes then 128x4 B scales]. The
    // peer's final destination is also the score kernel's TMA source.
    uint8_t* base;
    float* sc;
    int r;
    if constexpr(Flat) {
        base=k8;
        r=map.rank*map.local_span+local;
        sc=reinterpret_cast<float*>(base+ranks*map.local_span*index_dim)+r;
    } else {
        if constexpr(MC)k8+=map.rank*map.local_span*index3_bytes;
        base=k8+(local/tile)*tile*index3_bytes;
        r=local%tile;
        sc=reinterpret_cast<float*>(base+tile_bytes)+r;
    }
    if constexpr(MC) {
        unsigned a=v.lo.__x,b=v.hi.__x;
        unsigned c=__shfl_xor_sync(~0u,a,1),d=__shfl_xor_sync(~0u,b,1);
        if(!(lane&1))publish(reinterpret_cast<uint4*>(base)+r*8+lane/2,make_uint4(a,b,c,d));
        if(!lane)asm volatile("multimem.st.relaxed.sys.global.f32 [%0],%1;"
                               ::"l"(sc),"f"(scale):"memory");
        asm volatile("fence.proxy.alias;":::"memory");
    } else {
        reinterpret_cast<E8*>(base)[r*16+lane]=v;
        if(!lane)*sc=scale;
    }
}

inline CUresult encode(CUtensorMap* map,const void* data,int height) {
    const cuuint64_t shape[]={128,cuuint64_t(height)},pitch[]={128};
    const cuuint32_t tile_shape[]={128,128},step[]={1,1};
    return cuTensorMapEncodeTiled(map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,
                                 const_cast<void*>(data),shape,pitch,tile_shape,step,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
struct Maps { CUtensorMap q,k; };

__device__ __forceinline__ void tma(unsigned dst,const CUtensorMap* map,int row,unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(0),"r"(row),"r"(bar):"memory");
}

__device__ __forceinline__ float weighted(float (&v)[32],const float* w) {
    float2 a[2]={};
    #pragma unroll
    for(int j=0;j<32;j+=4) {
        float2 w0,w1;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];"
                     :"=f"(w0.x),"=f"(w0.y),"=f"(w1.x),"=f"(w1.y):"r"(sm(w+j)));
        float2 x=make_float2(v[j],v[j+1]);
        float2 y=make_float2(v[j+2],v[j+3]);
        a[0]=__ffma2_rn(__fadd2_rn(x,make_float2(fabsf(x.x),fabsf(x.y))),w0,a[0]);
        a[1]=__ffma2_rn(__fadd2_rn(y,make_float2(fabsf(y.x),fabsf(y.y))),w1,a[1]);
    }
    float2 z=__fadd2_rn(a[0],a[1]);
    return .5f*(z.x+z.y);
}

// Four K stages, two TMEM accumulators. A task is a consecutive range
// of (4 query rows x 128 keys). Keys stay owner-major throughout.
constexpr int depth=4,tmem_slots=2,dynamic_bytes=(depth+1)*tile_bytes;
constexpr int grid=296;
static_assert(size_t(grid)*(index3_max_span/tile)*(index3_max_steps/ranks/4)<(1u<<31));
__global__ __launch_bounds__(320,2) void score44(
        const __grid_constant__ Maps maps,Layout map,const float* weights,
        const uint8_t* panel,float* out) {
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(128) float scales[depth][128];
    __shared__ __align__(16) float sw[128];
    __shared__ u64 ready[depth],done[depth],free_k[depth];
    __shared__ unsigned tmem;
    int tid=threadIdx.x,warp=tid/32;
    int m=map.steps/ranks, stride=map.local_span;
    int tiles=stride*ranks/tile;
    int total=tiles*(m/4);
    int begin=blockIdx.x*total/gridDim.x;
    int limit=(blockIdx.x+1)*total/gridDim.x;
    unsigned b=sm(arena),a=b+tile_bytes;
    if(warp==8) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                     ::"r"(sm(&tmem)),"n"(tmem_slots*128):"memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;":::"memory");
    }
    int qb=begin/tiles;
    while(begin<limit) {
        int row=4*qb,base=begin-qb*tiles,n=min(limit-begin,tiles-base);
        if(tid<128)sw[tid]=weights[32*row+tid];
        if(tid==256) {
            #pragma unroll
            for(int j=0;j<depth;++j) {
                init(sm(ready+j));
                init(sm(done+j));
                init_readers(sm(free_k+j),4);
            }
            asm volatile("fence.proxy.async.shared::cta;":::"memory");
        }
        __syncthreads();
        unsigned dest=tmem;
        if(tid==256) {
            #pragma unroll 1
            for(int i=0;i<n;++i) {
                int c=i%depth;
                wait(sm(ready+c),(i/depth)&1);
                if(i>=tmem_slots)
                    wait(sm(free_k+(i-tmem_slots)%depth),((i-tmem_slots)/depth)&1);
                after_sync();
                multiply(dest+128*(i%tmem_slots),a+c*tile_bytes,b,sm(done+c));
            }
        } else if(tid==288) {
            #pragma unroll 1
            for(int i=0;i<n;++i) {
                int c=i%depth,k=base+i;
                auto bar=sm(ready+c);
                if(i>=depth)wait(sm(free_k+c),((i/depth)&1)^1);
                if(i==0)tma(b,&maps.q,row*32,bar);
                tma(a+c*tile_bytes,&maps.k,k*index3_bytes,bar);
                auto src=panel+k*tile*index3_bytes+tile_bytes;
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                             "[%0],[%1],512,[%2];"::"r"(sm(scales[c])),"l"(src),"r"(bar):"memory");
                arrive(bar,tile_bytes*(i==0?2:1)+512);
            }
        } else if(tid<256) {
            unsigned src=dest+((warp%4)<<21);
            int stop=map.lengths[0]+map.rank*m+row+1;
            #pragma unroll 1
            for(int i=tid/128;i<n;i+=2) {
                int c=i%depth,k=(base+i)*128+tid%128;
                int owner=k/stride,local=k-owner*stride;
                int logical=local*ranks+owner;
                int off=(owner*m+row)*stride+local;
                wait(sm(done+c),(i/depth)&1);
                after_sync();
                float scale=scales[c][tid%128];
                #pragma unroll
                for(int q=0;q<4;++q) {
                    float x[32];
                    issue32(src+128*(i%tmem_slots)+32*q,x);
                    wait32();
                    if(q==3)release_warp(sm(free_k+c));
                    float result=weighted(x,sw+q*32)*scale;
                    out[off+q*stride]=logical<stop+q?result:-CUDART_INF_F;
                }
            }
            before_sync();
        }
        __syncthreads();
        begin+=n;
        ++qb;
        if(tid==256 && begin<limit) {
            #pragma unroll
            for(int j=0;j<depth;++j) {
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(sm(ready+j)):"memory");
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(sm(done+j)):"memory");
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(sm(free_k+j)):"memory");
            }
        }
    }
    if(warp==8) {
        after_sync();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"::"r"(tmem),"n"(128*tmem_slots):"memory");
    }
}
inline bool valid(Layout m) {
    return index3_panel(m) && m.pages;
}
} // namespace fp3

template<bool Flat>
static cudaError_t pack_impl(Layout map,const bf* q,const bf* gates,const bf* index,
                                  uint8_t* q8,float* w,uint8_t* k8,int multicast,cudaStream_t stream) {
    using namespace fp3;
    if(!(Flat?index5_panel(map):valid(map)) || !q || !gates || !index || !q8 || !w || !k8)
        return cudaErrorInvalidValue;
    int blocks=(map.steps/ranks*num_heads+map.local_span)/16;
    auto fn=multicast?pack<true,Flat>:pack<false,Flat>;
    fn<<<blocks,256,0,stream>>>(map,reinterpret_cast<const B8*>(q),gates,
                                reinterpret_cast<const B8*>(index),reinterpret_cast<E8*>(q8),w,k8);
    return cudaGetLastError();
}

extern "C" cudaError_t index3_pack(Layout map,const bf* q,const bf* gates,const bf* index,
                                  uint8_t* q8,float* w,uint8_t* k8,int multicast,cudaStream_t stream) {
    return pack_impl<false>(map,q,gates,index,q8,w,k8,multicast,stream);
}

extern "C" cudaError_t index5_pack(Layout map,const bf* q,const bf* gates,const bf* index,
                                  uint8_t* q8,float* w,uint8_t* k8,int multicast,cudaStream_t stream) {
    return pack_impl<true>(map,q,gates,index,q8,w,k8,multicast,stream);
}

extern "C" cudaError_t index3_score(Layout map,const uint8_t* q8,const float* w,
                                    const uint8_t* k8,float* scores,cudaStream_t stream) {
    using namespace fp3;
    if(!valid(map) || !q8 || !w || !k8 || !scores)return cudaErrorInvalidValue;
    Maps maps;
    if(encode(&maps.q,q8,map.steps/ranks*num_heads)!=CUDA_SUCCESS ||
       encode(&maps.k,k8,map.local_span*ranks/tile*index3_bytes)!=CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    static auto ok=cudaFuncSetAttribute(score44,cudaFuncAttributeMaxDynamicSharedMemorySize,dynamic_bytes);
    if(ok!=cudaSuccess)return ok;
    score44<<<grid,320,dynamic_bytes,stream>>>(maps,map,w,k8,scores);
    return cudaGetLastError();
}
} // namespace cloudsllm::dcp
