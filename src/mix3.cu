#include "cloudsllm/residual3.cuh"
#include <cstring>
#include <cstdint>

namespace cloudsllm::residual3 {
using ops::Mix;
namespace {
constexpr int Hidden=7168, Items=14;
using Pair = __nv_bfloat162;
constexpr int Threads=256;
constexpr int RowBytes=Hidden*sizeof(bf);
static_assert(Threads*2*Items==Hidden && (RowBytes%128)==0);

__device__ __forceinline__ unsigned address(const void* p){
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void await_slot(unsigned addr,int phase){
    int ready;
    do {
        asm volatile("{.reg .pred p; "
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; "
                     "selp.u32 %0,1,0,p;}"
                     :"=r"(ready):"r"(addr),"r"(phase):"memory");
    } while(!ready);
}

template<int S>
__device__ __forceinline__ void load_slot(const Mix &a, unsigned barrier,
        Pair* buf,int row,int start){
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                 ::"r"(barrier),"n"(S*RowBytes):"memory");
    #pragma unroll
    for(int j=0;j<S;++j){
        const bf* src=a.residual[start+j]+row*Hidden;
        auto dest=address(buf+j*(Hidden/2));
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0],[%1],%2,[%3];"
                     ::"r"(dest),"l"(src),"n"(RowBytes),"r"(barrier):"memory");
    }
}

__device__ __forceinline__ float half_sum(float v){
    #pragma unroll
    for(int d=8;d;d>>=1)v+=__shfl_xor_sync(0xffffffffu,v,d);
    return v;
}

__device__ __forceinline__ float2 fma2(float2 a,float2 b,float2 c){
    float2 d;
    asm("{.reg .b64 x,y,z,t;"
        "mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; mov.b64 z,{%6,%7};"
        "fma.rn.f32x2 t,x,y,z; mov.b64 {%0,%1},t;}"
        :"=f"(d.x),"=f"(d.y):"f"(a.x),"f"(a.y),"f"(b.x),"f"(b.y),"f"(c.x),"f"(c.y));
    return d;
}
// Preserve the two BF16 bit patterns in a single word. The conventional
// unpack in the SM103a disassembly generated a byte permutation followed
// by two shifts, rather than this shift and mask.
__device__ __forceinline__ float2 unpack(Pair value){
    unsigned u;
    memcpy(&u,&value,sizeof u);
    return make_float2(__uint_as_float(u<<16),__uint_as_float(u&0xffff0000u));
}
__device__ __forceinline__ float2 mul2(float2 a,float2 b){
    float2 d;
    asm("{.reg .b64 x,y,t;"
        "mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5};"
        "mul.rn.f32x2 t,x,y; mov.b64 {%0,%1},t;}"
        :"=f"(d.x),"=f"(d.y):"f"(a.x),"f"(a.y),"f"(b.x),"f"(b.y));
    return d;
}
// One physical warp produces two partials per residual. Each represents
// 32 consecutive values, reduced using the logical 16,8,4,2,1 XOR order.
template<bool VectorTree>
__device__ __forceinline__ float combine_pair(float (&v)[2]){
    float x=v[0],y=v[1];
    #pragma unroll
    for(int d=8;d;d>>=1){
        float u=__shfl_xor_sync(0xffffffffu,x,d),w=__shfl_xor_sync(0xffffffffu,y,d);
        if constexpr(VectorTree)asm("{.reg .b64 a,b,c;"
            "mov.b64 a,{%0,%1};mov.b64 b,{%2,%3};"
            "add.rn.f32x2 c,a,b;mov.b64 {%0,%1},c;}"
            :"+f"(x),"+f"(y):"f"(u),"f"(w));
        else{x+=u;y+=w;}
    }
    return x+y;
}
template<bool VectorTree>
__device__ __forceinline__ void partial(const Pair* src, const float2 (&q)[Items],
                                        Pair (&v)[Items],float* sums){
    float d[2]={}, ss[2]={};
    int t=threadIdx.x;
    #pragma unroll
    for(int i=0;i<Items;++i){
        Pair p=src[t+i*Threads];
        v[i]=p;
        float2 x=unpack(p);
        float2 a=fma2(x,q[i],make_float2(d[0],d[1]));
        float2 b=fma2(x,x,make_float2(ss[0],ss[1]));
        d[0]=a.x; d[1]=a.y; ss[0]=b.x; ss[1]=b.y;
    }
    float dot=combine_pair<VectorTree>(d);
    float sq=combine_pair<VectorTree>(ss);
    if(!(t&15)){
        sums[t/16]=dot;
        sums[t/16+16]=sq;
    }
}

// Each lane of the lead warp reduces one residual.  Four vector loads
// reproduce the second 16-way XOR tree; no regrouping of the summands.
__device__ __forceinline__ float sum16(const float* values){
    const auto* u=reinterpret_cast<const float4*>(values);
    float4 a=u[0],b=u[1],c=u[2],d=u[3];
    float x=(a.x+c.x)+(b.x+d.x);
    float y=(a.y+c.y)+(b.y+d.y);
    float z=(a.z+c.z)+(b.z+d.z);
    float w=(a.w+c.w)+(b.w+d.w);
    return (x+z)+(y+w);
}
template<int K>
__device__ __forceinline__ void direct(const float (&parts)[K][36],float* prob){
    int lane=threadIdx.x;
    float z=-3.402823466e38f;
    if(lane<K){
        float d=sum16(parts[lane]),ss=sum16(parts[lane]+16);
        z=d*rsqrtf(ss/Hidden+1e-5f);
    }
    float maximum;
    asm("redux.sync.max.f32 %0,%1,0xffffffff;":"=f"(maximum):"f"(z));
    // Warp maximum, but the denominator is ordered, not a tree sum.
    float e=expf(z-maximum),sum=0;
    #pragma unroll
    for(int i=0;i<K;++i)sum+=__shfl_sync(0xffffffffu,e,i);
    if(lane<K)prob[lane]=e/sum;
}


// Two input rows per iteration, double-buffered in shared memory. Reuse
// the exact two-lane reduction and the intermediate BF16 rounding of 55.
__global__ __launch_bounds__(Threads,2)
void pair_norm(const __grid_constant__ Mix a,int m) {
    extern __shared__ __align__(128) unsigned char mem[];
    auto tile=reinterpret_cast<Pair*>(mem);
    __shared__ unsigned long long flags[4];
    __shared__ __align__(16) float parts[2][36];
    __shared__ float prob[2],tmp[16];
    int t=threadIdx.x;
    if(t<4)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(address(flags+t)):"memory");
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
    if(!t){
        #pragma unroll
        for(int i=0;i<4;i++){
            int row=blockIdx.x+(i/2)*gridDim.x;
            if(row<m)load_slot<1>(a,address(flags+i),tile+i*(Hidden/2),row,i%2);
        }
    }
    float2 q[Items];
    Pair gamma[Items];
    #pragma unroll
    for(int i=0;i<Items;i++){
        q[i]=reinterpret_cast<const float2*>(a.query)[t+Threads*i];
        gamma[i]=reinterpret_cast<const Pair*>(a.gamma)[t+Threads*i];
    }
    int step=0;
    #pragma unroll 1
    for(int row=blockIdx.x;row<m;row+=gridDim.x,step++) {
        Pair saved[2][Items];
        #pragma unroll
        for(int i=0;i<2;i++) {
            int slot=(step&1)*2+i;
            auto src=tile+slot*(Hidden/2);
            await_slot(address(flags+slot),(step/2)&1);
            partial<false>(src,q,saved[i],parts[i]);
            __syncthreads();
            int next=row+2*gridDim.x;
            if(!t && next<m)load_slot<1>(a,address(flags+slot),src,next,i);
        }
        if(t<32)direct<2>(parts,prob);
        __syncthreads();
        float2 acc[Items];
        float ss[2]={};
        #pragma unroll
        for(int j=0;j<Items;j++) {
            float2 u=mul2(make_float2(prob[0],prob[0]),unpack(saved[0][j]));
            float2 v=fma2(make_float2(prob[1],prob[1]),unpack(saved[1][j]),u);
            Pair z=__float22bfloat162_rn(v);
            if(a.mixed)reinterpret_cast<Pair*>(a.mixed+row*Hidden)[t+Threads*j]=z;
            acc[j]=unpack(z);
            float2 sq=fma2(acc[j],acc[j],make_float2(ss[0],ss[1]));
            ss[0]=sq.x;ss[1]=sq.y;
        }
        float part=combine_pair<false>(ss);
        if(!(t&15))tmp[t/16]=part;
        __syncthreads();
        float scale=rsqrtf(half_sum(tmp[t&15])/Hidden+1e-5f);
        #pragma unroll
        for(int i=0;i<Items;i++) {
            auto dst=reinterpret_cast<Pair*>(a.normalized+row*Hidden);
            dst[t+Threads*i]=__float22bfloat162_rn(
                mul2(mul2(acc[i],make_float2(scale,scale)),unpack(gamma[i])));
        }
    }
}

// Seven warps x four disjoint 8-element vectors per thread, no inactive
// elements, plus one producer warp. One 256-thread CTA can use 255 regs.
constexpr int T=224,N=16,V=Hidden/8;
struct alignas(16) B8 {Pair x[4];};
__device__ __forceinline__ float reduce(float v){
    #pragma unroll
    for(int i=16;i;i>>=1)v+=__shfl_xor_sync(0xffffffff,v,i);
    return v;
}
__device__ __forceinline__ float2 dupf(float v){return make_float2(v,v);}
__device__ __forceinline__ void ready(){asm volatile("bar.sync 1,224;":::"memory");}

template<int K,int S,int Slots,bool Fuse>
__global__ __launch_bounds__(256,(K==2 && S<=2)?2:1) void online(const __grid_constant__ Mix a,int m,
                                               const bf* extra,bf* prefix){
    constexpr int G=(K+S-1)/S, R=K-(G-1)*S;
    constexpr int Cap=R+int(Fuse)>S?R+int(Fuse):S;
    static_assert(Cap*Slots<=15 && T*N*2==Hidden);
    extern __shared__ __align__(128) unsigned char space[];
    auto buf=reinterpret_cast<B8*>(space);
    __shared__ unsigned long long full[Slots],free_slot[Slots];
    __shared__ float2 partial[2][7][S];
    __shared__ float rms[7];
    int t=threadIdx.x;
    if(t<Slots){
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(address(full+t)):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],224;"::"r"(address(free_slot+t)):"memory");
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
    if(t>=T){
        if(t==T){
            int step=0;
            #pragma unroll 1
            for(int row=blockIdx.x;row<m;row+=gridDim.x){
                #pragma unroll
                for(int g=0;g<G;g++,step++){
                    int slot=step%Slots, num=(g==G-1?R+int(Fuse):S);
                    if(step>=Slots)await_slot(address(free_slot+slot),((step/Slots)-1)&1);
                    unsigned barrier=address(full+slot);
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                                 ::"r"(barrier),"r"(num*RowBytes):"memory");
                    #pragma unroll
                    for(int j=0;j<Cap;j++){
                        if(j>=num)continue;
                        int r=g*S+j;
                        const bf* src=(r==K?extra:a.residual[r])+row*Hidden;
                        auto dst=address(buf+(slot*Cap+j)*V);
                        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                      "[%0],[%1],%2,[%3];"
                                      ::"r"(dst),"l"(src),"n"(RowBytes),"r"(barrier):"memory");
                    }
                }
            }
        }
        return;
    }
    float2 q[N];
    B8 gamma[4];
    #pragma unroll
    for(int b=0;b<4;b++){
        int idx=t+T*b;
        gamma[b]=reinterpret_cast<const B8*>(a.gamma)[idx];
        #pragma unroll
        for(int j=0;j<4;j++)q[b*4+j]=reinterpret_cast<const float2*>(a.query)[idx*4+j];
    }
    int lane=t&31,warp=t>>5,step=0;
    #pragma unroll 1
    for(int row=blockIdx.x;row<m;row+=gridDim.x){
        float2 acc[N]={};
        float sum=0.f, peak=-3.402823466e38f;
        #pragma unroll
        for(int g=0;g<G;g++,step++){
            int num=g==G-1?R:S;
            int slot=step%Slots;
            await_slot(address(full+slot),(step/Slots)&1);
            B8 value[S][4];
            float2 sq[S]={},dot[S]={};
            #pragma unroll
            for(int b=0;b<4;b++){
                int idx=t+T*b;
                #pragma unroll
                for(int r=0;r<num;r++){
                    B8 v=buf[(slot*Cap+r)*V+idx];
                    if(Fuse && g==G-1 && r==R-1){
                        B8 delta=buf[(slot*Cap+R)*V+idx];
                        #pragma unroll
                        for(int j=0;j<4;j++)v.x[j]=__hadd2(v.x[j],delta.x[j]);
                        reinterpret_cast<B8*>(prefix)[row*V+idx]=v;
                    }
                    value[r][b]=v;
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        float2 f=unpack(v.x[j]);
                        dot[r]=fma2(f,q[b*4+j],dot[r]);
                        sq[r]=fma2(f,f,sq[r]);
                    }
                }
            }
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"
                         ::"r"(address(free_slot+slot)):"memory");
            #pragma unroll
            for(int r=0;r<num;r++){
                float a0=reduce(dot[r].x+dot[r].y),a1=reduce(sq[r].x+sq[r].y);
                if(lane==0)partial[step&1][warp][r]=make_float2(a0,a1);
            }
            ready();
            float z=-3.402823466e38f;
            if(lane<num){
                float d=0.f,ss=0.f;
                #pragma unroll
                for(int w=0;w<7;w++){
                    float2 p=partial[step&1][w][lane];
                    d+=p.x;ss+=p.y;
                }
                z=d*rsqrtf(ss*(1.f/Hidden)+1.e-5f);
            }
            float cur;
            asm("redux.sync.max.f32 %0,%1,0xffffffff;":"=f"(cur):"f"(z));
            float mx=fmaxf(cur,peak);
            float corr=g?__expf(peak-mx):0.f;
            float p=__expf(z-mx);
            sum*=corr;peak=mx;
            float w[S];
            #pragma unroll
            for(int r=0;r<num;r++){
                w[r]=__shfl_sync(0xffffffff,p,r);
                sum+=w[r];
            }
            #pragma unroll
            for(int b=0;b<4;b++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 v=mul2(acc[4*b+j],dupf(corr));
                    #pragma unroll
                    for(int r=0;r<num;r++)
                        v=fma2(dupf(w[r]),unpack(value[r][b].x[j]),v);
                    acc[4*b+j]=v;
                }
            }
        }
        float2 ss={};
        #pragma unroll
        for(int i=0;i<N;i++)ss=fma2(acc[i],acc[i],ss);
        float v=reduce(ss.x+ss.y);
        if(!lane)rms[warp]=v;
        ready();
        float total=0.f;
        #pragma unroll
        for(int w=0;w<7;w++)total+=rms[w];
        float scale=rsqrtf(total*(1.f/Hidden)+sum*sum*1.e-5f);
        #pragma unroll
        for(int b=0;b<4;b++){
            B8 out,tap;
            #pragma unroll
            for(int j=0;j<4;j++){
                float2 x=acc[b*4+j];
                out.x[j]=__float22bfloat162_rn(mul2(mul2(x,dupf(scale)),unpack(gamma[b].x[j])));
                if(a.mixed)tap.x[j]=__float22bfloat162_rn(mul2(x,dupf(1.f/sum)));
            }
            int idx=row*V+t+b*T;
            reinterpret_cast<B8*>(a.normalized)[idx]=out;
            if(a.mixed)reinterpret_cast<B8*>(a.mixed)[idx]=tap;
        }
    }
}


template<int K,int S,int Slots,bool Fuse>
cudaError_t launch(Mix a,int m,const bf* extra,bf* prefix,cudaStream_t stream) {
    constexpr int R=K-((K-1)/S)*S;
    constexpr int bytes=Slots*(R+int(Fuse)>S?R+int(Fuse):S)*RowBytes;
    static const cudaError_t rc=cudaFuncSetAttribute(
        online<K,S,Slots,Fuse>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(rc!=cudaSuccess)return rc;
    // No PDL contract for the old bank and surrounding PyTorch operators.
    online<K,S,Slots,Fuse><<<m<148?m:148,256,bytes,stream>>>(a,m,extra,prefix);
    return cudaGetLastError();
}
template<int K>
cudaError_t select(Mix a,int m,const bf* extra,bf* prefix,cudaStream_t stream) {
    if(extra) {
        if constexpr(K==9) {
            if(m>=2048)return launch<9,5,2,true>(a,m,extra,prefix,stream);
        }
        return launch<K,3,3,true>(a,m,extra,prefix,stream);
    }
    if constexpr(K==2) {
        constexpr int bytes=RowBytes*4;
        static const cudaError_t rc=cudaFuncSetAttribute(
            pair_norm,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(rc!=cudaSuccess)return rc;
        pair_norm<<<m<296?m:296,256,bytes,stream>>>(a,m);
        return cudaGetLastError();
    } else return launch<K,3,3,false>(a,m,nullptr,nullptr,stream);
}
}  // namespace

cudaError_t mix(Mix a,int m,const bf* extra,bf* prefix,cudaStream_t s) {
    if(m<=0 || a.count<2 || a.count>9 || !a.query || !a.gamma || !a.normalized ||
       (!!extra!=!!prefix) || uintptr_t(a.query)%8 || uintptr_t(a.gamma)%16 ||
       uintptr_t(a.normalized)%16 || uintptr_t(a.mixed)%16 || uintptr_t(extra)%16 ||
       uintptr_t(prefix)%16)return cudaErrorInvalidValue;
    for(int i=0;i<a.count;++i)
        if(!a.residual[i] || uintptr_t(a.residual[i])%16)return cudaErrorInvalidValue;
    switch(a.count) {
        case 2: return select<2>(a,m,extra,prefix,s);
        case 3: return select<3>(a,m,extra,prefix,s);
        case 4: return select<4>(a,m,extra,prefix,s);
        case 5: return select<5>(a,m,extra,prefix,s);
        case 6: return select<6>(a,m,extra,prefix,s);
        case 7: return select<7>(a,m,extra,prefix,s);
        case 8: return select<8>(a,m,extra,prefix,s);
        case 9: return select<9>(a,m,extra,prefix,s);
        default:return cudaErrorInvalidValue;
    }
}
}  // namespace cloudsllm::residual3
