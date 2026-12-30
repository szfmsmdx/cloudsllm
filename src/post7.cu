#include "mix3_math.cuh"

// The producer warp group loads each residual exactly once. Consumers
// keep the first half in registers and revisit the second half in shared
// memory after softmax. Each half can be recycled independently.
namespace cloudsllm::residual3 {
namespace {
__device__ __forceinline__ void tree_sync() {
    asm volatile("bar.sync 2,256;":::"memory");
}

template<int K>
__global__ __launch_bounds__(384,1) void tree_rows(const __grid_constant__ Mix a,int m) {
    constexpr int S=(K+1)/2, R=K-S, P=Hidden/2;
    static_assert(K>=3 && K<=9 && Threads==256);
    extern __shared__ __align__(128) unsigned char space[];
    auto buf=reinterpret_cast<Pair*>(space);
    __shared__ unsigned long long full[2],free_slot[2];
    __shared__ __align__(16) float parts[K][36];
    __shared__ float prob[K],tmp[16];
    const int t=threadIdx.x;
    if(t<2) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(address(full+t)):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(address(free_slot+t)):"memory");
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
    if(t>=Threads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
        if(t==Threads) {
            int step=0;
            #pragma unroll 1
            for(int row=blockIdx.x;row<m;row+=gridDim.x,++step) {
                if(step) await_slot(address(free_slot),(step-1)&1);
                load_slot<S>(a,address(full),buf,row,0);
                if(step) await_slot(address(free_slot+1),(step-1)&1);
                load_slot<R>(a,address(full+1),buf+S*P,row,S);
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;":::"memory");
    float2 q[Items];
    Pair gamma[Items];
    #pragma unroll
    for(int j=0;j<Items;++j) {
        q[j]=reinterpret_cast<const float2*>(a.query)[t+Threads*j];
        gamma[j]=reinterpret_cast<const Pair*>(a.gamma)[t+Threads*j];
    }
    int step=0;
    #pragma unroll 1
    for(int row=blockIdx.x;row<m;row+=gridDim.x,++step) {
        Pair keep[S][Items];
        await_slot(address(full),step&1);
        #pragma unroll
        for(int r=0;r<S;++r) partial<true>(buf+r*P,q,keep[r],parts[r]);
        tree_sync();
        if(!t) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"
                            ::"r"(address(free_slot)):"memory");
        await_slot(address(full+1),step&1);
        #pragma unroll
        for(int r=S;r<K;++r) {
            Pair ignored[Items];
            partial<true>(buf+r*P,q,ignored,parts[r]);
        }
        tree_sync();
        if(t<32) direct<K>(parts,prob);
        tree_sync();
        float2 acc[Items]={};
        #pragma unroll
        for(int r=0;r<K;++r) {
            float w=prob[r];
            #pragma unroll
            for(int j=0;j<Items;++j) {
                Pair v=r<S ? keep[r][j] : buf[r*P+t+Threads*j];
                acc[j]=fma2(make_float2(w,w),unpack(v),acc[j]);
            }
        }
        float ss[2]={};
        #pragma unroll
        for(int j=0;j<Items;++j) {
            Pair z=__float22bfloat162_rn(acc[j]);
            if(a.mixed) reinterpret_cast<Pair*>(a.mixed+row*Hidden)[t+Threads*j]=z;
            acc[j]=unpack(z);
            float2 sq=fma2(acc[j],acc[j],make_float2(ss[0],ss[1]));
            ss[0]=sq.x;
            ss[1]=sq.y;
        }
        float part=combine_pair<true>(ss);
        if(!(t&15)) tmp[t/16]=part;
        tree_sync();
        if(!t) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"
                            ::"r"(address(free_slot+1)):"memory");
        float scale=rsqrtf(half_sum(tmp[t&15]+0.f)/Hidden+1e-5f);
        #pragma unroll
        for(int j=0;j<Items;++j) {
            auto dst=reinterpret_cast<Pair*>(a.normalized+row*Hidden);
            dst[t+Threads*j]=__float22bfloat162_rn(
                mul2(mul2(acc[j],make_float2(scale,scale)),unpack(gamma[j])));
        }
    }
}

template<int K>
cudaError_t tree_launch(Mix a,int rows,cudaStream_t stream) {
    constexpr int bytes=K*RowBytes;
    static const auto rc=cudaFuncSetAttribute(tree_rows<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(rc!=cudaSuccess)return rc;
    tree_rows<K><<<rows<148?rows:148,384,bytes,stream>>>(a,rows);
    return cudaGetLastError();
}
} // namespace

cudaError_t post7(ops::Mix a,int rows,cudaStream_t stream) {
    if(rows<150 || rows>240 || rows%5 || !a.query || !a.gamma || !a.normalized ||
       uintptr_t(a.query)%8 || uintptr_t(a.gamma)%16 || uintptr_t(a.normalized)%16 ||
       uintptr_t(a.mixed)%16 || a.count<2 || a.count>9) return cudaErrorInvalidValue;
    for(int i=0;i<a.count;++i)
        if(!a.residual[i] || uintptr_t(a.residual[i])%16) return cudaErrorInvalidValue;
    switch(a.count) {
        case 2: return mix(a,rows,nullptr,nullptr,stream);
        case 3: return tree_launch<3>(a,rows,stream);
        case 4: return tree_launch<4>(a,rows,stream);
        case 5: return tree_launch<5>(a,rows,stream);
        case 6: return tree_launch<6>(a,rows,stream);
        case 7: return tree_launch<7>(a,rows,stream);
        case 8: return tree_launch<8>(a,rows,stream);
        case 9: return tree_launch<9>(a,rows,stream);
        default:return cudaErrorInvalidValue;
    }
}
} // namespace cloudsllm::residual3
