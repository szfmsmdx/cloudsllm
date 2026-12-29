#include "kda3.hpp"
#include <cublasLt.h>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace cloudsllm::kda {
namespace {
constexpr int lengths[] = {2048, 4096, 8192, 16384};
constexpr int shapes = sizeof(lengths) / sizeof(lengths[0]);

int shape_id(int steps) {
    for (int i=0; i<shapes; ++i) if (lengths[i]==steps) return i;
    return -1;
}

// Once per device + host thread, not once per layer. A different Lt
// heuristic order is harmless; an absent matched tactic uses ATen mm.
struct Projection {
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t a{},b{},y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulAlgo_t algo{};
    bool ready = false;

    void init(int rows) {
        constexpr int width = 7168, pitch = joint_pitch;
        cublasOperation_t transpose = CUBLAS_OP_T;
        std::size_t workspace = 32u << 20;
        if (cublasLtCreate(&lt) ||
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                           &transpose, sizeof(transpose)) ||
            cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, width, pitch, width) ||
            cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, width, rows, width) ||
            cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, pitch, rows, pitch) ||
            cublasLtMatmulPreferenceCreate(&pref) ||
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &workspace, sizeof(workspace))) return;
        // Preserve the 2K/4K grid-b choice. For wider matrices require the
        // same no-split, no-workspace tactic, but not its heuristic position.
        cublasLtMatmulHeuristicResult_t choices[64]{};
        int count = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt,desc,a,b,y,y,pref,64,choices,&count)) return;
        for (int i=0; i<count; ++i) {
            if (rows<=4096 && i!=1) continue;
            auto &pick = choices[i];
            if (pick.state || pick.workspaceSize) continue;
            auto matches = [&](cublasLtMatmulAlgoConfigAttributes_t attribute, int target) {
                int value = -1;
                std::size_t written;
                return !cublasLtMatmulAlgoConfigGetAttribute(&pick.algo,attribute,&value,sizeof(value),&written)
                       && written == sizeof(value) && value == target;
            };
            if (!matches(CUBLASLT_ALGO_CONFIG_ID,66) || !matches(CUBLASLT_ALGO_CONFIG_TILE_ID,201) ||
                !matches(CUBLASLT_ALGO_CONFIG_SPLITK_NUM,1) ||
                !matches(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_REDUCTION_SCHEME_NONE)) continue;
            algo = pick.algo;
            ready = true;
            break;
        }
    }
    ~Projection() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (lt) cublasLtDestroy(lt);
    }
};
} // namespace

struct JointPlans {
    int device;
    Projection projections[shapes];
    explicit JointPlans(int index): device(index) {
        const char* value=std::getenv("CLOUDSLLM_WIDE4");
        const bool wide=value && std::strcmp(value,"1")==0;
        for (int i=0; i<shapes; ++i)
            if (lengths[i]<=4096 || wide) projections[i].init(lengths[i]);
    }
};

std::shared_ptr<JointPlans> joint_plans(int device) {
    static thread_local std::weak_ptr<JointPlans> cache;
    auto p = cache.lock();
    if (!p || p->device!=device) cache = p = std::make_shared<JointPlans>(device);
    return p;
}

bool planned(const JointPlans& plans, int rows) {
    int i=shape_id(rows);
    return i>=0 && plans.projections[i].ready;
}

int project_joint(const JointPlans& plans, int rows, const __nv_bfloat16* x,
                  const __nv_bfloat16* w, __nv_bfloat16* z, cudaStream_t stream) {
    const int i=shape_id(rows);
    if (i<0 || !plans.projections[i].ready) return -1;
    auto& p = plans.projections[i];
    const float alpha=1.f, beta=0.f;
    return int(cublasLtMatmul(p.lt,p.desc,&alpha,w,p.a,x,p.b,&beta,z,p.y,z,p.y,
                               &p.algo,nullptr,0,stream));
}


// Fixed-address micrograph holds only the recurrent primitive. Loading
// and saving the selected state is indexed on device, never via .item().
// It is not the engine's speculative decoding graph.
namespace {
using bf = __nv_bfloat16;
struct Captured {
    FiBuffers io{};
    cudaGraphExec_t graph{};
    cudaEvent_t last{};
};
Captured captured[shapes];
std::mutex capture_mutex;
int registered_device = -1;

constexpr int F=1536, Heads=12, Dim=128;
__device__ __forceinline__ unsigned pack(float a,float b) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(a)) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
__device__ __forceinline__ float sigmoid(float x) {return __fdividef(1.f,1.f+__expf(-x));}
__device__ __forceinline__ float4 load4(const bf* p) {
    uint2 u=*reinterpret_cast<const uint2*>(p);
    return {__uint_as_float(u.x<<16),__uint_as_float(u.x&0xffff0000u),
            __uint_as_float(u.y<<16),__uint_as_float(u.y&0xffff0000u)};
}

// Packed input fields: Q|K|V|G|f_a|beta|padding. A warp loads four
// channels and Rows+3 values per thread, sharing three convolution taps.
template<int Rows>
__global__ void convolve(const bf* z,const float4* conv,const bf* history,
                         bf* qkv,bf* beta,int steps,int pitch,const int* slots) {
    history += (slots ? slots[0] : 0) * 9 * F;
    int c=blockIdx.x*128+threadIdx.x%32*4;
    int base=(blockIdx.y*4+threadIdx.x/32)*Rows;
    if(blockIdx.x==0) {
        for(int j=threadIdx.x;j<Rows*4*6;j+=128) {
            int token=blockIdx.y*Rows*4+j/6;
            reinterpret_cast<unsigned*>(beta)[token*6+j%6]=
                *reinterpret_cast<const unsigned*>(z+token*pitch+6272+2*(j%6));
        }
    }
    float4 taps[4];
    #pragma unroll
    for(int j=0;j<4;++j)taps[j]=conv[c+j];
    float4 v[Rows+3];
    #pragma unroll
    for(int i=0;i<Rows+3;++i) {
        int t=base+i-3;
        v[i]=load4(t<0?history+((c/F)*3+t+3)*F+(c%F):z+t*pitch+c);
    }
    #pragma unroll
    for(int i=0;i<Rows;++i) {
        float y[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            float x=0;
            #pragma unroll
            for(int r=0;r<4;++r)
                x=fmaf(reinterpret_cast<float*>(&v[i+r])[j],reinterpret_cast<float*>(&taps[j])[r],x);
            y[j]=x*sigmoid(x);
        }
        int pos=((c/F)*steps+base+i)*F+c%F;
        *reinterpret_cast<uint2*>(qkv+pos)=make_uint2(pack(y[0],y[1]),pack(y[2],y[3]));
    }
}

// Commit history here, after all convolution blocks have read the old one.
template<int Rows>
__global__ void finish(const bf* z,const float4* norm,bf* history,bf* output,int steps,int pitch,
                        const bf* source,const int* slots) {
    history += (slots ? slots[0] : 0) * 9 * F;
    int index=blockIdx.x*4+threadIdx.x/32;
    int first=index*Rows,lane=threadIdx.x%32;
    auto w=norm[lane];
    float4 values[Rows],gates[Rows];
    #pragma unroll
    for(int i=0;i<Rows;++i) {
        int pos=(first+i)*Dim+lane*4;
        values[i]=load4(source+pos);
        gates[i]=load4(z+4608+pos+first/Heads*(pitch-F));
    }
    #pragma unroll
    for(int i=0;i<Rows;++i) {
        auto y=values[i],g=gates[i];
        float sum=y.x*y.x+y.y*y.y+y.z*y.z+y.w*y.w;
        #pragma unroll
        for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
        float inv=rsqrtf(sum/Dim+1e-5f);
        int pos=(first+i)*Dim+lane*4;
        *reinterpret_cast<uint2*>(output+pos)=make_uint2(
            pack(y.x*inv*w.x*sigmoid(g.x),y.y*inv*w.y*sigmoid(g.y)),
            pack(y.z*inv*w.z*sigmoid(g.z),y.w*inv*w.w*sigmoid(g.w)));
    }
    if(index<108) {
        int p=index/36,age=index/12%3,i=(index%12)*Dim+lane*4;
        auto src=z+(steps-3+age)*pitch+p*F+i;
        auto dst=history+(p*3+age)*F+i;
        *reinterpret_cast<uint2*>(dst)=*reinterpret_cast<const uint2*>(src);
    }
}

template<bool Save>
__global__ void stage(Arguments a, FiBuffers io) {
    const int i=blockIdx.x*blockDim.x + threadIdx.x;
    constexpr int State4 = Heads*Dim*Dim/4;
    if (i < State4) {
        const int slot = a.slots ? a.slots[0] : 0;
        auto state = reinterpret_cast<float4*>(a.state) + slot*State4;
        auto memory = reinterpret_cast<float4*>(io.memory);
        if constexpr (Save) state[i] = memory[i];
        else memory[i] = state[i];
    }
    if constexpr (!Save) {
        if (i < F) io.dt_bias[i] = a.dt_bias[i];
        if (i < Heads) io.a_log[i] = a.a_log[i];
        if (i < a.steps*F/8)
            reinterpret_cast<uint4*>(io.forget)[i] = reinterpret_cast<const uint4*>(a.f)[i];
    }
}
} // namespace

extern "C" cudaError_t cloudsllm_kda3_register(int steps, cudaGraphExec_t graph, FiBuffers io) {
    int id=shape_id(steps);
    if (id<0 || !graph || !io.qkv || !io.forget || !io.beta ||
        !io.a_log || !io.dt_bias || !io.memory || !io.out) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> guard(capture_mutex);
    auto& plan = captured[id];
    int device;
    auto rc=cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    if (plan.graph || (registered_device>=0 && device!=registered_device))
        return cudaErrorInvalidValue;
    // Wide mode aliases the fixed I/O buffers, never the captured graphs'
    // private pools. Serialize every user of the same slab on one event.
    for (const auto& other : captured)
        if (other.io.qkv==io.qkv) plan.last=other.last;
    if (!plan.last) {
        rc=cudaEventCreateWithFlags(&plan.last,cudaEventDisableTiming);
        if (rc != cudaSuccess) return rc;
    }
    plan.graph=graph;
    plan.io=io;
    registered_device=device;
    return cudaSuccess;
}

extern "C" cudaError_t cloudsllm_kda3_fi(Arguments a,cudaStream_t stream) {
    const int id=shape_id(a.steps);
    if (a.batch!=1 || a.heads!=Heads || id<0 || a.journal ||
        !a.q || !a.f || !a.output || !a.state || !a.history || !a.norm ||
        !a.conv || !a.a_log || !a.dt_bias) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> guard(capture_mutex);
    const auto& plan=captured[id];
    int device;
    auto rc=cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    if (!plan.graph || registered_device!=device) return cudaErrorInvalidResourceHandle;
    auto io=plan.io;
    // Serialise reuse across streams. In-order stream execution otherwise
    // suffices, but resuming a request may switch streams.
    rc=cudaStreamWaitEvent(stream,plan.last,0);
    if (rc != cudaSuccess) return rc;
    stage<false><<<a.steps*F/(8*256),256,0,stream>>>(a,io);
    rc=cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    convolve<8><<<dim3(36,a.steps/32),128,0,stream>>>(a.q,
        reinterpret_cast<const float4*>(a.conv),a.history,io.qkv,io.beta,
        a.steps,joint_pitch,a.slots);
    rc=cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    rc=cudaGraphLaunch(plan.graph,stream);
    if (rc != cudaSuccess) return rc;
    finish<2><<<a.steps*Heads/8,128,0,stream>>>(a.q,
        reinterpret_cast<const float4*>(a.norm),a.history,a.output,
        a.steps,joint_pitch,io.out,a.slots);
    rc=cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    stage<true><<<Heads*Dim*Dim/(4*256),256,0,stream>>>(a,io);
    rc=cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    return cudaEventRecord(plan.last,stream);
}
} // namespace cloudsllm::kda
