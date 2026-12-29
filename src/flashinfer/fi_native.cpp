// Optional EP2 x TP4 engine adapter. All graph-visible storage except the
// caller's result is allocated before the first network forward.
#include "fi_native.hpp"
#include "fi_settings.hpp"
#include "adapt.h"
#include "cloudsllm/network.hpp"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <set>
#include <string_view>
#include <vector>

namespace cloudsllm::fi {
namespace {
using at::Tensor;
constexpr int H = 3584, I = 768, K = 16, E = 448, matrix = H*I;
using Projected=std::pair<Tensor,Tensor>;

bool enabled4(const char* key) {
    auto v=std::getenv(key);
    return v && std::string_view(v)=="1";
}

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
    decltype(&fi_front4) front4=nullptr;
    decltype(&fi_latent4) latent4=nullptr;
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
        if (config.wide_capacity) {
            front4 = required<decltype(front4)>(cuda,"fi_front4");
            latent4 = required<decltype(latent4)>(cuda,"fi_latent4");
        }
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
    unsigned wide_seen=0;

    explicit State(int rank_) : api(Api::instance()), cfg(api.config), rank(rank_),
                                stream(c10::cuda::getCurrentCUDAStream().stream()) {
        verify_stream();
        cudaDeviceProp props{};
        cuda_ok(cudaGetDeviceProperties(&props,rank));
        TORCH_CHECK(props.major==10 && props.minor==3,"This FI package requires SM103");
        const auto opts=at::TensorOptions().dtype(at::kByte).device(at::kCUDA,rank);
        arena=at::empty({int64_t(cfg.arena_mib)<<20},opts);
        const int rows=std::max(cfg.capacity,cfg.wide_capacity);
        scratch_y=at::empty({rows,H},opts.dtype(at::kBFloat16));
        if (cfg.precision) {
            xq=at::empty({rows,H},opts);
            xs=at::empty({rows,H/32},opts);
        }
        ids=at::empty({rows,K},opts.dtype(at::kInt));
        if (cfg.route!=1) mix=at::empty({rows,K},opts.dtype(at::kBFloat16));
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
                 const Tensor& normalized,bool wide4=false,const Tensor& routed_slot={},
                 const Tensor& mx_scales={}) {
        verify_stream();
        const int64_t tokens=x.size(0);
        const bool prepared=mx_scales.defined();
        if (prepared)
            TORCH_CHECK(wide4 && cfg.k31() && mx_scales.device()==x.device() &&
                        mx_scales.scalar_type()==at::kByte && mx_scales.is_contiguous() &&
                        mx_scales.sizes()==at::IntArrayRef({tokens,H/32}),"Invalid LATENT4 scales");
        TORCH_CHECK(x.is_contiguous() && global.is_contiguous() && normalized.is_contiguous() &&
                    x.scalar_type()==(prepared ? at::kByte : cfg.activation()==2 ? at::kFloat : at::kBFloat16) &&
                    global.scalar_type()==at::kLong && normalized.scalar_type()==at::kFloat &&
                    global.sizes()==at::IntArrayRef({tokens,K}) && normalized.sizes()==global.sizes() &&
                    x.sizes()==at::IntArrayRef({tokens,H}) && x.get_device()==rank &&
                    global.device()==x.device() && normalized.device()==x.device(),
                    "Invalid FI latent or global route tensors");
        const bool wide=wide4 && cfg.k31();
        TORCH_CHECK(!wide || (cfg.wide_capacity && (tokens==8192 || tokens==16384)),
                    "WIDE4 requires FI initialization before model load and a qualified T");
        const bool direct=wide && routed_slot.defined();
        if (direct) {
            TORCH_CHECK(routed_slot.is_contiguous() && routed_slot.device()==x.device() &&
                        routed_slot.scalar_type()==at::kBFloat16 && routed_slot.sizes()==x.sizes() &&
                        !(uintptr_t(routed_slot.const_data_ptr()) & 15), "invalid FI BF16 output slot");
        }
        const int cap=wide ? cfg.wide_capacity : cfg.capacity;
        Tensor result=direct ? routed_slot : at::empty({tokens,H},normalized.options());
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
        TORCH_CHECK(!direct || (a.route==1 && a.precision==2 && !a.deferred));
        for (int64_t t=0;t<tokens;t+=cap) {
            a.out=direct ? result.data_ptr<at::BFloat16>()+t*H : scratch_y.data_ptr();
            a.tokens=int(std::min<int64_t>(tokens-t,cap));
            auto tactic=cfg.tactics.find(a.tokens);
            // Eager A/B only. Captured graphs retain the tactic used at capture.
            if (tactic!=cfg.tactics.end() && enabled4("CLOUDSLLM_FI_BASELINE6"))
                tactic=cfg.tactics.end();
            if (cfg.k31() && (cfg.routing(a.tokens)!=a.route || cfg.finalize(a.tokens)!=a.deferred))
                tactic=cfg.tactics.end();
            a.tile=tactic==cfg.tactics.end() ? -1 : tactic->second.first;
            a.tactic=tactic==cfg.tactics.end() ? -1 : tactic->second.second;
            auto* coeff=normalized.data_ptr<float>()+t*K;
            a.mix=a.route==1 ? static_cast<void*>(coeff) : mix.data_ptr();
            cuda_ok(api.routes(global.const_data_ptr<int64_t>()+t*K,coeff,&a));
            if (prepared) {
                a.xq=x.data_ptr<uint8_t>()+t*H;
                a.xs=mx_scales.data_ptr<uint8_t>()+t*(H/32);
            } else if (cfg.activation()==2) {
                auto front=wide && a.tokens>=8192 ? api.front4 : api.front;
                cuda_ok(front(x.const_data_ptr<float>()+t*H,H,&a));
            }
            else a.x=x.data_ptr<at::BFloat16>()+t*H;
            checked(api.run(&a));
            if (!ready) peak=std::max(peak,a.used);
            if (a.deferred)
                cuda_ok(api.reduce(&a,result.data_ptr<float>()+t*H));
            else if (!direct)
                result.narrow(0,t,a.tokens).copy_(scratch_y.narrow(0,0,a.tokens),true);
        }
        if (wide && ready && !rank) {
            unsigned bit=1u<<((tokens==16384)+2*int(direct));
            if (!(wide_seen&bit)) {
                wide_seen|=bit;
                std::cerr<<"[fi4] T="<<tokens<<" launch="<<a.tokens<<" calls="<<(tokens+cap-1)/cap
                         <<" arena_used="<<a.used<<" direct_bf16="<<int(direct)
                         <<" route="<<a.route<<" deferred="<<a.deferred<<"\n";
            }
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
int Runtime::capacity(bool wide4) const {
    return wide4 && state_->cfg.wide_capacity ? state_->cfg.wide_capacity : state_->cfg.capacity;
}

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
        if (n<=cfg.capacity) shapes.insert(n);
    }
    auto opts=packed.options();
    const int rows=cfg.wide_capacity ? 16384 : cfg.capacity;
    auto x=at::full({rows,H},0.25,opts.dtype(fp32_latent()?at::kFloat:at::kBFloat16));
    auto probabilities=at::full({rows,K},1./K,opts.dtype(at::kFloat));
    auto j=at::arange(int64_t(rows)*K,opts.dtype(at::kLong));
    auto ids=(at::floor_divide(j,2).remainder(E)+j.remainder(2)*E).view({rows,K});
    std::vector<Tensor> checks;
    for (int n:shapes) {
        auto y=m.apply(packed,scales,x.narrow(0,0,n),ids.narrow(0,0,n),probabilities.narrow(0,0,n));
        checks.push_back(y.abs().amax());
    }
    if (cfg.wide_capacity) {
        // Poison the direct destination to catch a missing chunk or a bad
        // output pointer offset before a real request can enter a collective.
        auto destination=at::empty({rows,H},opts.dtype(at::kBFloat16));
        for (int n:{8192,16384}) {
            auto slot=destination.narrow(0,0,n);
            slot.fill_(NAN);
            auto y=m.apply(packed,scales,x.narrow(0,0,n),ids.narrow(0,0,n),
                           probabilities.narrow(0,0,n),true,slot);
            TORCH_CHECK(y.data_ptr()==slot.data_ptr(),"FI did not finalize into the reserved slot");
            checks.push_back(y.abs().amax().to(at::kFloat));
        }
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
                 <<" wide_cap="<<cfg.wide_capacity
                 <<" shapes="<<shapes.size()<<" arena_mib="<<cfg.arena_mib
                 <<" first_layer_preflight_ms="<<std::chrono::duration<double,std::milli>(
                        std::chrono::steady_clock::now()-started).count()
                 <<" peak_preflight_bytes="<<m.peak<<'\n';
}

namespace {
enum class Share { nvls, nccl, fp32 };

Share sharing(bool have_slot) {
    auto name=std::getenv("CLOUDSLLM_LATENT4_IMPL");
    if (!name || !*name) return have_slot ? Share::nvls : Share::nccl;
    if (std::string_view(name)=="nvls") return Share::nvls;
    if (std::string_view(name)=="nccl") return Share::nccl;
    if (std::string_view(name)=="fp32") return Share::fp32;
    TORCH_CHECK(false,"CLOUDSLLM_LATENT4_IMPL expects nvls, nccl, or fp32");
}

const char* label(Share mode) {
    return mode==Share::nvls ? "nvls" : mode==Share::nccl ? "nccl" : "fp32";
}

// Diagnostic only. Isolate cuBLAS shape effects from a possible bug in
// quantization, transport or rank ordering. Each input row is checked once
// for GEMM differences and all eight destination copies are checked for
// transport errors. The full-GEMM control is recomputed on the current X.
void audit4(const Api& api,cudaStream_t stream,const Parallel& group,Share mode,
            const Tensor& x,const Tensor& down,const Tensor& part,const Projected& out) {
    auto quant=[&](const Tensor& a) -> Projected {
        auto q=at::empty_like(a,a.options().dtype(at::kByte));
        auto s=at::empty({a.size(0),H/32},q.options());
        FiRun run{};
        run.tokens=int(a.size(0)); run.precision=2; run.stream=stream;
        run.xq=q.data_ptr(); run.xs=s.data_ptr();
        auto fn=run.tokens<8192 ? api.front : api.front4;
        cuda_ok(fn(a.const_data_ptr<float>(),H,&run));
        return {q,s};
    };
    const int n=int(x.size(0)),m=n/8,offset=group.rank()*m;
    auto ref=at::mm(x,down.t(),at::kFloat);
    auto [rq,rs]=quant(ref);
    auto [lq,ls]=quant(part);
    auto [q,s]=out.second.defined() ? out : quant(out.first);
    auto expected_q=group.gather(lq).view({n,H});
    auto expected_s=group.gather(ls).view({n,H/32});
    auto counters=at::stack({
        part.view(at::kInt).ne(ref.narrow(0,offset,m).view(at::kInt)).sum(),
        lq.ne(rq.narrow(0,offset,m)).sum(),ls.ne(rs.narrow(0,offset,m)).sum(),
        q.ne(expected_q).sum(),s.ne(expected_s).sum(),
        at::isfinite(part).logical_not().sum()});
    auto all=group.gather(counters).sum(0,false).cpu().contiguous();
    auto p=all.const_data_ptr<int64_t>();
    TORCH_CHECK(!p[3] && !p[4] && !p[5],"LATENT4 transport error: q=",p[3],
                " scale=",p[4]," nonfinite=",p[5]);
    if (!group.rank()) {
        struct Stats { int layers=0; int64_t f=0,q=0,s=0; };
        static thread_local Stats total[3][2];
        auto& t=total[int(mode)][n==16384];
        ++t.layers; t.f+=p[0]; t.q+=p[1]; t.s+=p[2];
        if (t.layers==1 || !(t.layers%92))
            std::cerr<<"[latent4] audit impl="<<label(mode)<<" T="<<n<<" layers="<<t.layers
                     <<" transport_diff=0 fp32_diff="<<t.f<<" mx_diff="<<t.q<<" scale_diff="<<t.s
                     <<" mx_total="<<int64_t(t.layers)*n*H<<"\n";
    }
}
} // namespace

Projected Runtime::project4(const Parallel& group,const Tensor& x,const Tensor& down,
                            const Tensor& slot) const {
    auto& m=*state_;
    m.verify_stream();
    if (!m.cfg.wide_capacity || !enabled4("CLOUDSLLM_LATENT4"))
        return {at::mm(x,down.t(),at::kFloat),Tensor()};
    const int n=int(x.size(0)),rows=n/8,rank=group.rank();
    TORCH_CHECK((n==8192 || n==16384) && rank==m.rank && x.get_device()==rank &&
                x.scalar_type()==at::kBFloat16 && x.sizes()==at::IntArrayRef({n,7168}) &&
                down.scalar_type()==at::kBFloat16 && down.device()==x.device() &&
                down.sizes()==at::IntArrayRef({H,7168}),"Invalid LATENT4 inputs");
    auto mode=sharing(slot.defined());
    auto part=at::mm(x.narrow(0,rank*rows,rows),down.t(),at::kFloat);
    auto bytes=x.options().dtype(at::kByte);
    Projected result;
    if (mode==Share::fp32) {
        result.first=group.gather(part).view({n,H});
    } else if (mode==Share::nccl) {
        auto q=at::empty({rows,H},bytes),s=at::empty({rows,H/32},bytes);
        cuda_ok(m.api.latent4(part.const_data_ptr<float>(),q.data_ptr<uint8_t>(),s.data_ptr<uint8_t>(),
                              rows,0,m.stream));
        result.first=group.gather(q).view({n,H});
        result.second=group.gather(s).view({n,H/32});
    } else {
        // Reuse only the beginning of the routed destination. Shared experts
        // are live immediately after it. Never alias FI's X and Y buffers.
        const int count=n*H,size=count+count/32,offset=rank*rows*H;
        TORCH_CHECK(slot.defined() && slot.device()==x.device() && slot.is_contiguous() &&
                    slot.scalar_type()==at::kBFloat16 && slot.sizes()==at::IntArrayRef({n,H}) &&
                    slot.data_ptr()==group.stage3() && group.multicast3() && size<=int(slot.nbytes()),
                    "LATENT4 nvls requires the first routed TAIL3 slot");
        auto mc=static_cast<uint8_t*>(group.multicast3());
        auto panel=at::empty({size},bytes);
        group.fence3();
        cuda_ok(m.api.latent4(part.const_data_ptr<float>(),mc+offset,mc+count+offset/32,
                              rows,1,m.stream));
        group.fence3();
        cuda_ok(cudaMemcpyAsync(panel.data_ptr(),slot.const_data_ptr(),size,
                                cudaMemcpyDeviceToDevice,m.stream));
        group.fence3();
        result.first=panel.narrow(0,0,count).view({n,H});
        result.second=panel.narrow(0,count,count/32).view({n,H/32});
    }
    if (!rank) {
        static thread_local bool seen[3][2]{};
        auto& hit=seen[int(mode)][n==16384];
        if (!hit)
            std::cerr<<"[latent4] hit impl="<<label(mode)<<" T="<<n<<" local="<<rows
                     <<" gathered_bytes="<<int64_t(n)*H*(mode==Share::fp32 ? 128 : 33)/32<<"\n";
        hit=true;
    }
    if (enabled4("CLOUDSLLM_LATENT4_AUDIT") || enabled4("CLOUDSLLM_MX3_SHADOW"))
        audit4(m.api,m.stream,group,mode,x,down,part,result);
    return result;
}

Tensor Runtime::run(const Tensor& packed,const Tensor& scales,const Tensor& latent,
                    const Tensor& global_ids,const Tensor& normalized,
                    bool wide4,const Tensor& routed_slot,const Tensor& mx_scales) const {
    TORCH_CHECK(state_->ready,"FI model did not pass startup");
    return state_->apply(packed,scales,latent,global_ids,normalized,wide4,routed_slot,mx_scales);
}
} // namespace cloudsllm::fi
