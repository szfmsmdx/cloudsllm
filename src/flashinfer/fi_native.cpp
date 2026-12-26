// Optional EP2 x TP4 engine adapter. All graph-visible storage except the
// caller's result is allocated before the first network forward.
#include "fi_native.hpp"
#include "fi_settings.hpp"
#include "adapt.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <mutex>
#include <set>
#include <vector>

namespace cloudsllm::fi {
namespace {
using at::Tensor;
constexpr int H = 3584, I = 768, K = 16, E = 448, matrix = H*I;

void checked(const char* error) {
    TORCH_CHECK(!error, "FlashInfer 0.7.2: ", error ? error : "");
}
void cuda_ok(int code) {
    TORCH_CHECK(code == int(cudaSuccess), "FlashInfer adapter CUDA error ",
                cudaGetErrorString(static_cast<cudaError_t>(code)));
}

void* module(const std::filesystem::path& path, int visibility) {
    void* result = dlopen(path.c_str(), RTLD_NOW | visibility);
    TORCH_CHECK(result, "Cannot load ",path.string(),": ",dlerror());
    return result;
}
template<class T> T required(void* lib, const char* key) {
    auto symbol = reinterpret_cast<T>(dlsym(lib,key));
    TORCH_CHECK(symbol, "Missing FlashInfer adapter entry ",key);
    return symbol;
}

// Only loaded for explicitly selected FI models. Retain DSO mappings until
// process exit so captured kernels never outlive their registrations.
struct Api {
    Settings config;
    decltype(&fi_run) run;
    decltype(&fi_configs) configs;
    decltype(&fi_pack) pack;
    decltype(&fi_routes) routes;
    decltype(&fi_front) front;
    decltype(&fi_reduce) reduce;
    Api() {
        auto host = module(config.libraries/"bridge.so",RTLD_GLOBAL);
        auto cuda = module(config.libraries/"adapt.so",RTLD_LOCAL);
        TORCH_CHECK(required<decltype(&fi_bridge_signature)>(host,"fi_bridge_signature")() == fi_signature &&
                    required<decltype(&fi_adapt_signature)>(cuda,"fi_adapt_signature")() == fi_signature,
                    "Incompatible FI bridge or CUDA adapter build");
        auto open = required<decltype(&fi_open)>(host,"fi_open");
        run = required<decltype(run)>(host,"fi_run");
        configs = required<decltype(configs)>(host,"fi_configs");
        pack = required<decltype(pack)>(cuda,"fi_pack");
        routes = required<decltype(routes)>(cuda,"fi_routes");
        front = required<decltype(front)>(cuda,"fi_front");
        reduce = required<decltype(reduce)>(cuda,"fi_reduce");
        auto moe = config.package/"fused_moe_trtllm_sm100.so";
        auto quant = config.package/"mxfp8_quantization_sm100.so";
        checked(open(moe.c_str(),(config.package/"cubins").c_str(),config.precision==1 ? quant.c_str() : nullptr));
    }
    static const Api& instance() {
        static const Api api;
        return api;
    }
};

struct Layout {
    uint8_t *w13,*s13,*w2,*s2;
    Layout(const Tensor& w, const Tensor& s, int offset=0) {
        uint8_t* weights = w.data_ptr<uint8_t>();
        uint8_t* scales = s.data_ptr<uint8_t>();
        w13 = weights + offset*matrix;
        s13 = scales + offset*(matrix/16);
        w2 = weights + E*matrix + offset*(matrix/2);
        s2 = scales + E*(matrix/16) + offset*(matrix/32);
    }
};
} // namespace

struct Runtime::State {
    const Api& api;
    const Settings& cfg;
    int rank;
    cudaStream_t stream;
    Tensor arena, scratch_y, xq, xs, ids, mix, alpha, beta;
    bool ready=false;
    size_t peak=0;

    explicit State(int rank_) : api(Api::instance()), cfg(api.config), rank(rank_),
                                stream(c10::cuda::getCurrentCUDAStream().stream()) {
        verify_stream();
        cudaDeviceProp props{};
        cuda_ok(cudaGetDeviceProperties(&props,rank));
        TORCH_CHECK(props.major==10 && props.minor==3,"This FI package requires SM103");
        const auto opts=at::TensorOptions().dtype(at::kByte).device(at::kCUDA,rank);
        arena=at::empty({int64_t(cfg.arena_mib)<<20},opts);
        scratch_y=at::empty({cfg.capacity,H},opts.dtype(at::kBFloat16));
        if (cfg.precision) {
            xq=at::empty({cfg.capacity,H},opts);
            xs=at::empty({cfg.capacity,H/32},opts);
        }
        ids=at::empty({cfg.capacity,K},opts.dtype(at::kInt));
        if (cfg.route!=1) mix=at::empty({cfg.capacity,K},opts.dtype(at::kBFloat16));
        alpha=at::full({E},4.,opts.dtype(at::kFloat));
        beta=at::full({E},25.,opts.dtype(at::kFloat));
    }

    void verify_stream() const {
        const auto current=c10::cuda::getCurrentCUDAStream();
        TORCH_CHECK(current.device_index()==rank && current.stream()==stream,
                    "FI workspace requires one device and one serial CUDA stream per rank");
    }

    void validate(int n,int tile,int tactic) const {
        int count=0;
        checked(api.configs(n,cfg.activation(),nullptr,0,&count));
        TORCH_CHECK(count>0 && count<(1<<20),"No valid FI tactic for tokens=",n);
        std::vector<int> pairs(size_t(count)*2);
        const int capacity=count;
        checked(api.configs(n,cfg.activation(),pairs.data(),capacity,&count));
        TORCH_CHECK(count<=capacity,"FI tactics changed during initialization");
        for (int i=0;i<count;++i)
            if (pairs[2*i]==tile && pairs[2*i+1]==tactic) return;
        TORCH_CHECK(false,"Invalid FI tactic ",tile,"/",tactic," for T=",n);
    }

    Tensor apply(const Tensor& w,const Tensor& s,const Tensor& x,const Tensor& global,
                 const Tensor& normalized) {
        verify_stream();
        const int64_t tokens=x.size(0);
        TORCH_CHECK(x.is_contiguous() && global.is_contiguous() && normalized.is_contiguous() &&
                    x.scalar_type()==(cfg.activation()==2 ? at::kFloat : at::kBFloat16) &&
                    global.scalar_type()==at::kLong && normalized.scalar_type()==at::kFloat &&
                    global.sizes()==at::IntArrayRef({tokens,K}) && normalized.sizes()==global.sizes() &&
                    x.sizes()==at::IntArrayRef({tokens,H}) && x.get_device()==rank &&
                    global.device()==x.device() && normalized.device()==x.device(),
                    "Invalid FI latent or global route tensors");
        Tensor result=at::empty({tokens,H},normalized.options());
        Layout layout(w,s);
        FiRun a{};
        a.stream=stream;
        a.arena=arena.data_ptr();
        a.capacity=arena.nbytes();
        a.device=rank;
        a.ep=rank/4;
        a.precision=cfg.activation();
        // The reference gates these decisions on the size of the original
        // routed batch, before we split an oversized invocation for workspace.
        a.route=cfg.routing(tokens);
        a.deferred=cfg.finalize(tokens);
        a.enable_pdl=cfg.pdl;
        a.ids=ids.data_ptr();
        a.xq=cfg.precision ? xq.data_ptr() : nullptr;
        a.xs=cfg.precision ? xs.data_ptr() : nullptr;
        a.w13=layout.w13;
        a.s13=layout.s13;
        a.w2=layout.w2;
        a.s2=layout.s2;
        a.alpha=alpha.data_ptr();
        a.beta=beta.data_ptr();
        a.out=scratch_y.data_ptr();
        for (int64_t t=0;t<tokens;t+=cfg.capacity) {
            a.tokens=int(std::min<int64_t>(tokens-t,cfg.capacity));
            auto tactic=cfg.tactics.find(a.tokens);
            if (cfg.k31() && (cfg.routing(a.tokens)!=a.route || cfg.finalize(a.tokens)!=a.deferred))
                tactic=cfg.tactics.end();
            a.tile=tactic==cfg.tactics.end() ? -1 : tactic->second.first;
            a.tactic=tactic==cfg.tactics.end() ? -1 : tactic->second.second;
            auto* coeff=normalized.data_ptr<float>()+t*K;
            a.mix=a.route==1 ? static_cast<void*>(coeff) : mix.data_ptr();
            cuda_ok(api.routes(global.const_data_ptr<int64_t>()+t*K,coeff,&a));
            if (cfg.activation()==2)
                cuda_ok(api.front(x.const_data_ptr<float>()+t*H,H,&a));
            else a.x=x.data_ptr<at::BFloat16>()+t*H;
            checked(api.run(&a));
            if (!ready) peak=std::max(peak,a.used);
            if (a.deferred)
                cuda_ok(api.reduce(&a,result.data_ptr<float>()+t*H));
            else
                result.narrow(0,t,a.tokens).copy_(scratch_y.narrow(0,0,a.tokens),true);
        }
        return result;
    }
};

Runtime::Runtime(int rank) : state_(std::make_unique<State>(rank)) {}
Runtime::~Runtime()=default;
std::shared_ptr<Runtime> Runtime::acquire(int rank) {
    static std::mutex lock;
    static std::weak_ptr<Runtime> current;
    std::lock_guard guard(lock);
    auto handle=current.lock();
    if (!handle) {
        handle.reset(new Runtime(rank));
        current=handle;
    }
    TORCH_CHECK(handle->state_->rank==rank,"FI requires one CUDA device per process");
    handle->state_->verify_stream();
    return handle;
}
bool Runtime::fp32_latent() const { return state_->cfg.activation()==2; }
int Runtime::capacity() const { return state_->cfg.capacity; }

void Runtime::upload(int begin,const Tensor& weights,const Tensor& scales,
                     Tensor& dst,Tensor& factors) const {
    auto& m=*state_;
    m.verify_stream();
    const int count=int(weights.size(0));
    const auto nw=weights.numel(), ns=scales.numel();
    TORCH_CHECK(begin>=0 && count>0 && count<=E-begin &&
                nw==count*3LL*matrix/2 && ns==count*3LL*matrix/32 &&
                dst.numel()==E*3LL*matrix/2 && factors.numel()==E*3LL*matrix/32 &&
                nw+ns<=m.arena.numel() && weights.is_contiguous() && scales.is_contiguous(),
                "Invalid FI staging chunk");
    // Repack directly into the final allocations. DMA and
    // kernels are serial on this stream. The next chunk reuses the arena.
    auto tmp_w=m.arena.narrow(0,0,nw), tmp_s=m.arena.narrow(0,nw,ns);
    tmp_w.copy_(weights.view(-1),true);
    tmp_s.copy_(scales.view(-1),true);
    Layout out(dst,factors,begin);
    cuda_ok(m.api.pack(tmp_w.data_ptr(),tmp_s.data_ptr(),out.w13,out.s13,out.w2,out.s2,count,m.stream));
}

void Runtime::preflight(const Tensor& packed,const Tensor& scales) {
    auto& m=*state_;
    if (m.ready) return;
    const auto& cfg=m.cfg;
    const auto started=std::chrono::steady_clock::now();
    std::set<int> shapes={1,cfg.capacity};
    if (cfg.k31()) shapes.insert({64,65,73,74});
    for (int n=5;n<=240;n+=5) shapes.insert(n);
    for (int n=256;n<cfg.capacity;n*=2) shapes.insert(n);
    for (auto& [n,pair]:cfg.tactics) {
        m.validate(n,pair.first,pair.second);
        shapes.insert(n);
    }
    auto opts=packed.options();
    auto x=at::full({cfg.capacity,H},0.25,opts.dtype(fp32_latent()?at::kFloat:at::kBFloat16));
    auto probabilities=at::full({cfg.capacity,K},1./K,opts.dtype(at::kFloat));
    auto j=at::arange(int64_t(cfg.capacity)*K,opts.dtype(at::kLong));
    auto ids=(at::floor_divide(j,2).remainder(E)+j.remainder(2)*E).view({cfg.capacity,K});
    std::vector<Tensor> checks;
    for (int n:shapes) {
        auto y=m.apply(packed,scales,x.narrow(0,0,n),ids.narrow(0,0,n),probabilities.narrow(0,0,n));
        checks.push_back(y.abs().amax());
    }
    auto remote=(at::arange(K,opts.dtype(at::kLong))+(1-m.rank/4)*E).expand({5,K}).contiguous();
    auto zero=m.apply(packed,scales,x.narrow(0,0,5),remote,probabilities.narrow(0,0,5));
    auto values=at::stack(checks);
    TORCH_CHECK((at::isfinite(values)&(values>0)).all().item<bool>() &&
                zero.eq(0).all().item<bool>(),
                "FI startup produced invalid local outputs or nonzero remote-only sums");
    m.ready=true;
    if (m.rank==0)
        std::cerr<<"fi072_ready precision="<<Settings::required("CLOUDSLLM_FI_PRECISION")
                 <<" route="<<Settings::required("CLOUDSLLM_FI_ROUTE")
                 <<" reduction="<<Settings::required("CLOUDSLLM_FI_REDUCTION")
                 <<(cfg.k31() ? " resolved=front,packed_le64_else_fp32,deferred_le73_else_bf16" : "")
                 <<" cap="<<cfg.capacity<<" pdl="<<cfg.pdl<<" overrides="<<cfg.tactics.size()
                 <<" shapes="<<shapes.size()<<" arena_mib="<<cfg.arena_mib
                 <<" first_layer_preflight_ms="<<std::chrono::duration<double,std::milli>(
                        std::chrono::steady_clock::now()-started).count()
                 <<" peak_preflight_bytes="<<m.peak<<'\n';
}

Tensor Runtime::run(const Tensor& packed,const Tensor& scales,const Tensor& latent,
                    const Tensor& global_ids,const Tensor& normalized) const {
    TORCH_CHECK(state_->ready,"FI model did not pass startup");
    return state_->apply(packed,scales,latent,global_ids,normalized);
}
} // namespace cloudsllm::fi
