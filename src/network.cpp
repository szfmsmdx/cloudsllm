#include "cloudsllm/network.hpp"
#include "cloudsllm/matched.hpp"
#include "cloudsllm/reduce.hpp"
#include "cloudsllm/checkpoint.hpp"
#include <cstdlib>
#include "cloudsllm/paged.hpp"
#include "cloudsllm/experts.hpp"
#include "cloudsllm/gate_rows.hpp"
#include "cloudsllm/kda.cuh"
#include "cloudsllm/kda_prefill.cuh"
#include "kda3.hpp"
#include "reduce4.hpp"
#include "pipe6.hpp"
#include "decode7.hpp"
#include <cstdio>
#include "cloudsllm/ops.cuh"
#include "cloudsllm/residual3.cuh"
#include "cloudsllm/weights.hpp"

#include <ATen/ATen.h>
#include "cloudsllm/timing.hpp"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <nccl.h>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>

namespace cloudsllm {
using at::Tensor;
using ops::bf;
namespace {
constexpr int tp = 8, width = 7168, heads = 12, vocab = 163840;
constexpr int latent = 512, kv_dim = 576;
cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
void check(ncclResult_t rc) {
    TORCH_CHECK(rc == ncclSuccess, "NCCL: ", ncclGetErrorString(rc));
}
ncclDataType_t nccl_type(at::ScalarType t) {
    if (t == at::kBFloat16) return ncclBfloat16;
    if (t == at::kFloat) return ncclFloat32;
    if (t == at::kInt) return ncclInt32;
    if (t == at::kLong) return ncclInt64;
    if (t == at::kByte) return ncclUint8;
    TORCH_CHECK(false, "Unrecognized collective dtype");
}
void check_data(int rank, const Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.get_device() == rank && t.is_contiguous() && t.numel() > 0,
                "Expected nonempty contiguous tensor on TP device");
}
bf* ptr(const Tensor& x) {
    TORCH_CHECK(x.is_contiguous(), "Non-contiguous BF16 input");
    return reinterpret_cast<bf*>(x.data_ptr<at::BFloat16>());
}
Tensor project(const Tensor& x, const Tensor& w) { return at::mm(x, w.t()); }
Tensor out_proj(const Tensor& x,const Tensor& w,Tensor dst) {
    if (!dst.defined()) return project(x,w);
    at::mm_out(dst,x,w.t());
    return dst;
}
Tensor rms(const Tensor& x, const Tensor& norm) {
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.size(1) == norm.numel() &&
                (x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16));
    auto out = at::empty(x.sizes(), norm.options());
    C10_CUDA_CHECK(ops::normalize(x.const_data_ptr(), x.scalar_type() == at::kFloat,
                                 ptr(norm),ptr(out),x.size(0),x.size(1),x.stride(0),stream()));
    return out;
}
} // namespace

std::string unique_id() {
    ncclUniqueId id;
    check(ncclGetUniqueId(&id));
    return {id.internal, sizeof(id.internal)};
}
struct Parallel::Impl {
    ncclComm_t comm = nullptr;
    std::unique_ptr<PeerReduce> peer;
    Tensor storage3;
    void* multicast3 = nullptr;
    int rank;
};
Parallel::Parallel(const std::string& id, int rank) : impl_(std::make_unique<Impl>()) {
    ncclUniqueId key;
    TORCH_CHECK(id.size() == sizeof(key.internal) && rank >= 0 && rank < tp);
    std::memcpy(key.internal, id.data(), id.size());
    impl_->rank = rank;
    check(ncclCommInitRank(&impl_->comm, tp, key, rank));
    if (auto* size=std::getenv("CLOUDSLLM_PEER_MIB")) {
        int mib=std::stoi(size);
        TORCH_CHECK(mib>=0 && mib<=1024);
        if (mib) {
            impl_->peer=PeerReduce::create(*this,size_t(mib)<<20);
            if (!rank) std::cerr<<"Peer reduce enabled="<<bool(impl_->peer)<<" cap_mib="<<mib<<"\n";
        }
    }
}
Parallel::~Parallel() { if (impl_->comm) ncclCommDestroy(impl_->comm); }
int Parallel::rank() const { return impl_->rank; }
void Parallel::attach_tail3(Tensor buffer, std::uint64_t multicast) {
    check_data(rank(),buffer);
    TORCH_CHECK(!impl_->storage3.defined() && buffer.scalar_type()==at::kBFloat16 &&
                buffer.dim()==1 &&
                (buffer.numel()==residual3::buffer_elems(residual3::narrow_rows) ||
                 buffer.numel()==residual3::buffer_elems(residual3::wide_rows)) &&
                multicast && !(multicast%16) && !(std::uintptr_t(ptr(buffer))%16),
                "Invalid TP8 symmetric arena");
    impl_->storage3=std::move(buffer);
    impl_->multicast3=reinterpret_cast<void*>(multicast);
    if(!rank())std::cerr<<"[arena3] TP8 NVLS "<<(storage3().numel()>>19)<<" MiB attached\n";
}
const Tensor& Parallel::storage3() const { return impl_->storage3; }
void* Parallel::stage3() const { return storage3().defined()?ptr(storage3()):nullptr; }
void* Parallel::multicast3() const { return impl_->multicast3; }
namespace {
residual3::Arena arena3(const Parallel& group) {
    TORCH_CHECK(group.multicast3(),"Enable NVLS at rendezvous before selecting a multicast path");
    namespace r=residual3;
    const bool wide=group.storage3().numel()==r::buffer_elems(r::wide_rows);
    return {static_cast<bf*>(group.stage3()),static_cast<bf*>(group.multicast3()),
            wide?r::wide_rows:r::narrow_rows};
}
bool enabled3(const char* key) {
    auto* v=std::getenv(key);
    return v && std::strcmp(v,"1")==0;
}
} // namespace
void Parallel::fence3() const {
    C10_CUDA_CHECK(residual3::fence(arena3(*this),stream()));
}
void Parallel::reduce(Tensor& x) const {
    check_data(rank(), x);
    if (impl_->peer && impl_->peer->run(x)) return;
    check(ncclAllReduce(x.const_data_ptr(), x.mutable_data_ptr(), x.numel(),
                        nccl_type(x.scalar_type()), ncclSum, impl_->comm, stream()));
}
void Parallel::broadcast(Tensor x) const {
    check_data(rank(), x);
    check(ncclBroadcast(x.const_data_ptr(), x.mutable_data_ptr(), x.numel(),
                        nccl_type(x.scalar_type()), 0, impl_->comm, stream()));
}
Tensor Parallel::exchange(const Tensor& x) const {
    check_data(rank(),x);
    TORCH_CHECK(x.size(0) == tp);
    auto y = at::empty_like(x);
    check(ncclAlltoAll(x.const_data_ptr(),y.mutable_data_ptr(),x.numel()/tp,
                       nccl_type(x.scalar_type()),impl_->comm,stream()));
    return y;
}
Tensor Parallel::gather(const Tensor& x) const {
    check_data(rank(),x);
    auto shape = x.sizes().vec();
    shape.insert(shape.begin(),tp);
    Tensor y = at::empty(shape, x.options());
    check(ncclAllGather(x.const_data_ptr(), y.mutable_data_ptr(), x.numel(),
                        nccl_type(x.scalar_type()), impl_->comm, stream()));
    return y;
}

namespace {
enum class MixPath { base, fused, tree };

struct MixNorm {
    Tensor query, gamma;
    MixNorm(const Weights& w, const std::string& pre, const std::string& norm)
        : query(w.get(pre+"_proj.weight").flatten().to(at::kFloat) *
                w.get(pre+"_norm.weight").to(at::kFloat)), gamma(w.get(norm+".weight")) {
        TORCH_CHECK(query.numel() == width && gamma.numel() == width);
    }
    ops::Mix inputs(const std::vector<Tensor>& completed,const Tensor& partial,Tensor& out) const {
        ops::Mix a{};
        TORCH_CHECK(completed.size() <= 8 && partial.size(1) == width);
        for (auto& x : completed) a.residual[a.count++] = ptr(x);
        a.residual[a.count++] = ptr(partial);
        a.query = query.data_ptr<float>();
        a.gamma = ptr(gamma);
        out = at::empty_like(partial);
        a.normalized = ptr(out);
        return a;
    }
    Tensor run(const std::vector<Tensor>& completed, const Tensor& partial,
               MixPath path, Tensor* tap=nullptr,
               const Tensor* delta=nullptr, Tensor* updated=nullptr) const {
        Tensor out;
        auto a=inputs(completed,partial,out);
        if (tap) {
            *tap = at::empty_like(partial);
            a.mixed = ptr(*tap);
        }
        if(path==MixPath::fused && a.count>1) {
            C10_CUDA_CHECK(residual3::mix(a,partial.size(0),delta?ptr(*delta):nullptr,
                                         updated?ptr(*updated):nullptr,stream()));
        } else {
            TORCH_CHECK(!delta && !updated, "A pending prefix add requires fused mix");
            if(path==MixPath::tree && a.count>1) C10_CUDA_CHECK(residual3::post7(a,partial.size(0),stream()));
            else C10_CUDA_CHECK(ops::mix_norm(a, partial.size(0), stream()));
        }
        return out;
    }
};

// One lane per network. FRONT6 joins its MX publisher before FI; SHARED5
// then reuses the lane for reduce + RMS. ATen and FI stay on the main stream.
struct Shared5 {
    cudaStream_t side{};
    cudaEvent_t ready{}, done{};
    unsigned logged=0;
    Shared5()=default;
    Shared5(const Shared5&)=delete;
    Shared5& operator=(const Shared5&)=delete;
    ~Shared5() {
        if(done) cudaEventDestroy(done);
        if(ready) cudaEventDestroy(ready);
        if(side) cudaStreamDestroy(side);
    }
    static std::unique_ptr<Shared5> create() {
        auto lane=std::make_unique<Shared5>();
        C10_CUDA_CHECK(cudaStreamCreateWithPriority(&lane->side,cudaStreamNonBlocking,-1));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&lane->ready,cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&lane->done,cudaEventDisableTiming));
        return lane;
    }
    template<class Project>
    void run(const Parallel& group,residual3::Arena arena,const bf* gamma,bf* local,
             int rows,Project&& project_shared) {
        const auto main=stream();
        C10_CUDA_CHECK(cudaEventRecord(ready,main));
        C10_CUDA_CHECK(cudaStreamWaitEvent(side,ready,0));
        try {
            C10_CUDA_CHECK(residual3::norm(arena,gamma,local,rows,group.rank(),side));
            C10_CUDA_CHECK(cudaEventRecord(done,side));
            project_shared();
            // Charge main-stream work to projection; only exposed wait and
            // the remote visibility fence count toward reduce in this mode.
            timing::mark(timing::Stage::projection);
            C10_CUDA_CHECK(cudaStreamWaitEvent(main,done,0));
        } catch (...) {
            // Do not let the allocator reuse local while the side writes it.
            cudaStreamSynchronize(side);
            throw;
        }
        // RS entry used to follow all shared stores. A local event alone
        // cannot publish the other seven ranks' shared rows to finish().
        group.fence3();
    }
};

struct FeedForward {
    Tensor gate_up, down, reduce_in, norm, expand;
    std::optional<Experts> routed;

    FeedForward(const Weights& w, const std::string& pre, int layer) {
        const auto moe = pre + "block_sparse_moe.";
        const auto p = layer ? moe + "shared_experts." : pre + "mlp.";
        gate_up = at::cat({w.get(p+"gate_proj.weight",0),w.get(p+"up_proj.weight",0)},0);
        down = w.get(p+"down_proj.weight",1);
        if (layer) {
            reduce_in = w.get(moe+"routed_expert_down_proj.weight");
            norm = w.get(moe+"routed_expert_norm.weight");
            expand = w.get(moe+"routed_expert_up_proj.weight");
            routed.emplace(w,layer);
#ifdef CLOUDSLLM_USE_FLASHINFER
            if (routed->fp32_latent())
                TORCH_CHECK(gate_up.scalar_type()==at::kBFloat16 && down.scalar_type()==at::kBFloat16 &&
                            reduce_in.scalar_type()==at::kBFloat16 && reduce_in.size(0)==3584 &&
                            reduce_in.size(1)==7168 && norm.numel()==3584,
                            "FI front requires dense BF16 shared and latent projections");
#endif
        }
    }
    Tensor run(const Tensor& x, const Parallel& group, const Tensor* prefix, bool wide,
               Shared5* lane, bool verify5) const {
        timing::mark(timing::Stage::residual);
        matched::boundary("ffn_core",x.size(0));
        // Wide prefill: land both partial outputs in their final symmetric
        // slots. They do not alias the old prefix or the DSA result.
        Tensor shared, routed_slot;
        if (wide && prefix) {
            namespace r=residual3;
            int m=x.size(0);
            TORCH_CHECK(arena3(group).supports(m),"WIDE4 requires the wide arena at startup");
            const auto& buf=group.storage3();
            routed_slot=buf.narrow(0,0,m*r::latent).view({m,r::latent});
            shared=buf.narrow(0,m*r::latent,m*r::hidden).view({m,r::hidden});
        }
        Tensor gu, act;
        auto project_shared=[&] {
            gu=project(x,gate_up);
            act=at::empty({x.size(0),down.size(1)},x.options());
            C10_CUDA_CHECK(ops::situ(ptr(gu),ptr(act),act.size(0),act.size(1),stream()));
            shared=out_proj(act,down,shared);
        };
        if(!lane) project_shared();
        if (!routed) {
            group.reduce(shared);
            return shared;
        }
#ifdef CLOUDSLLM_USE_FLASHINFER
        // A non-null lane guarantees that the shared slot is not live yet.
        // During graph capture lane is null, even after an eager warm-up.
        front6::Lane publisher{};
        if(lane && enabled3("CLOUDSLLM_FRONT6"))
            publisher={lane->side,lane->ready,lane->done};
        auto out = routed->fp32_latent()
            ? routed->forward_fp32(group,x,reduce_in,wide,routed_slot,publisher,verify5)
            : routed->forward(group,x,project(x,reduce_in),wide,routed_slot,{},verify5);
#else
        auto out = routed->forward(group,x,project(x,reduce_in),wide,routed_slot,{},verify5);
#endif
        timing::mark(timing::Stage::experts);
        if(prefix) {
            // This branch returns the *complete new residual*, not an
            // increment. Keep the same BF16 rounding order as the SG tail.
            const int m=x.size(0), rank=group.rank();
            namespace r=residual3;
            auto arena=arena3(group);
            TORCH_CHECK(arena.supports(m) && out.numel()==m*r::latent &&
                        shared.numel()==m*r::hidden && norm.numel()==r::latent &&
                        prefix->numel()==m*r::hidden);
            const auto& buf=group.storage3();
            if(!routed_slot.defined() || out.data_ptr()!=routed_slot.data_ptr())
                buf.narrow(0,0,m*r::latent).view({m,r::latent}).copy_(out);
            if(!wide)
                buf.narrow(0,m*r::latent,m*r::hidden).view({m,r::hidden}).copy_(shared);
            auto local=at::empty({m/tp,r::latent},x.options());
            if(lane) {
                TORCH_CHECK(routed_slot.defined() && out.data_ptr()==routed_slot.data_ptr(),
                            "SHARED5 requires FI direct BF16 output");
                lane->run(group,arena,ptr(norm),ptr(local),m,project_shared);
            } else C10_CUDA_CHECK(r::norm(arena,ptr(norm),ptr(local),m,rank,stream()));
            timing::mark(timing::Stage::reduce);
            auto projected=project(local,expand);
            C10_CUDA_CHECK(r::finish(arena,ptr(projected),ptr(*prefix),m,rank,stream()));
            return buf.narrow(0,arena.output_offset(),m*r::hidden).view({m,r::hidden});
        }
        // One collective. FP32 routed sums and partial shared outputs have
        // different row widths, so use a flat buffer rather than row padding.
        auto flat = at::cat({out.flatten(),shared.flatten().to(at::kFloat)});
        group.reduce(flat);
        timing::mark(timing::Stage::reduce);
        auto reduced = flat.narrow(0,0,out.numel()).view_as(out);
        auto common = flat.narrow(0,out.numel(),shared.numel()).view_as(shared);
        return project(rms(reduced,norm),expand).add_(common.to(at::kBFloat16));
    }
};

struct Recurrent {
    Tensor qkvg, f_a, f_b, beta, output, conv, decay, bias, norm;
    Tensor packed_weight;
    std::shared_ptr<kda::JointPlans> plans;
    Tensor state, history, q, k, v, journal;
    kda::Arguments args{};
    static int mode() {
        const auto* v = std::getenv("CLOUDSLLM_KDA3");
        if (!v || !*v || std::strcmp(v,"0")==0) return 0;
        if (std::strcmp(v,"1")==0) return 1;
        if (std::strcmp(v,"2")==0) return 2;
        TORCH_CHECK(false, "CLOUDSLLM_KDA3 expects 0, 1, or 2");
    }
    Recurrent(const Weights& w, const std::string& p) {
        // Rows are grouped by projection so four outputs share a single GEMM.
        std::vector<Tensor> mats, filters;
        for (auto part : {"q","k","v","g"}) {
            mats.push_back(w.get(p+part+"_proj.weight",0));
            if (*part != 'g') filters.push_back(w.get(p+part+"_conv1d.weight",0));
        }
        qkvg = at::cat(mats,0);
        f_a = w.get(p+"f_a_proj.weight");
        f_b = w.get(p+"f_b_proj.weight",0);
        beta = w.get(p+"b_proj.weight",0);
        output = w.get(p+"o_proj.weight",1);
        conv = at::cat(filters,0);
        decay = w.get(p+"A_log").narrow(0,w.rank()*heads,heads);
        bias = w.get(p+"dt_bias",0);
        norm = w.get(p+"o_norm.weight");
        TORCH_CHECK(qkvg.size(0) == 4*heads*128 && beta.size(0) == heads &&
                    f_b.size(0) == heads*128 && conv.numel() == 3*heads*128*4 &&
                    bias.numel() == heads*128 && norm.numel() == 128);
        if (mode()) {
            TORCH_CHECK(f_a.size(0)==128 && f_a.size(1)==width && beta.size(1)==width);
            plans = kda::joint_plans(w.rank());
            packed_weight = at::cat({qkvg,f_a,beta,at::zeros({4,width},qkvg.options())},0);
            // The original projections still see contiguous rows, including
            // during verify. No second permanent copy of the layer weights.
            qkvg = packed_weight.narrow(0,0,6144);
            f_a = packed_weight.narrow(0,6144,128);
            beta = packed_weight.narrow(0,6272,12);
        }
    }
    void reset(int b) {
        state = at::zeros({b,heads,128,128},conv.options());
        history = at::zeros({b,3,3,heads,128},qkvg.options());
    }
    Tensor run(const Tensor& x, int b, int t, bool verify, const Tensor& slots, bool chunked, Tensor dst) {
        int selected = plans && chunked && !verify && kda::joint_shape(b,t,heads) ? mode() : 0;
        if (plans && chunked && !verify && kda::wide_shape(b,t,heads) &&
            enabled3("CLOUDSLLM_WIDE4") && mode()==2) selected=2;
        if (selected) {
            const int rows = b*t;
            const bool lt = kda::planned(*plans,rows);
            Tensor packed;
            if (lt) {
                packed = at::empty({rows,kda::joint_pitch},x.options());
                int code = kda::project_joint(*plans,rows,ptr(x),ptr(packed_weight),ptr(packed),stream());
                TORCH_CHECK(!code,"KDA3 projection launch error ",code);
            } else packed = project(x,packed_weight);
            auto f = project(packed.narrow(1,6144,128),f_b);
            auto y = at::empty_like(f);
            auto z = ptr(packed);
            kda::Arguments a{z,z+1536,z+3072,ptr(f),z+4608,z+6272,
                conv.data_ptr<float>(),decay.data_ptr<float>(),bias.data_ptr<float>(),
                norm.data_ptr<float>(),state.data_ptr<float>(),ptr(history),ptr(y),
                nullptr,b,t,heads,slots.defined() ? slots.const_data_ptr<int>() : nullptr};
            const bool fi = selected==2 && b==1;
            if (fi) {
                C10_CUDA_CHECK(kda::cloudsllm_kda3_fi(a,stream()));
            } else {
                auto bytes = kda::cloudsllm_kda_workspace(b,t,heads);
                auto workspace = at::empty({int64_t(bytes)},x.options().dtype(at::kByte));
                C10_CUDA_CHECK(kda::cloudsllm_kda_joint(a,workspace.data_ptr(),bytes,stream()));
            }
            static thread_local unsigned seen = 0;
            const unsigned bit = 1u << (rows>=8192 ? 8+(rows==16384) : (rows==4096)+2*(b>1)+4*fi);
            if (!(seen & bit)) {
                seen |= bit;
                std::cerr << "KDA3 hit " << (fi ? "fi" : "native") << " B=" << b
                          << " T=" << t << " lt=" << lt
                          << " slots=" << int(slots.defined()) << "\n";
            }
            return out_proj(y,output,dst);
        }
        auto z = project(x,qkvg).view({b*t,4,heads*128}).transpose(0,1).contiguous();
        auto f = project(project(x,f_a),f_b);
        auto logits = project(x,beta);
        auto y = at::empty_like(f);
        if (verify) {
            q = z[0]; k = z[1]; v = z[2];
            journal = at::empty({b,t,heads,3,128},state.options());
        }
        args = {ptr(z[0]),ptr(z[1]),ptr(z[2]),ptr(f),ptr(z[3]),ptr(logits),
                conv.data_ptr<float>(),decay.data_ptr<float>(),bias.data_ptr<float>(),
                norm.data_ptr<float>(),state.data_ptr<float>(),ptr(history),ptr(y),
                verify ? journal.data_ptr<float>() : nullptr,b,t,heads,slots.defined() ? slots.const_data_ptr<int>() : nullptr};
        if (chunked && !verify && t >= 64) {
            auto bytes = kda::cloudsllm_kda_workspace(b,t,heads);
            TORCH_CHECK(bytes>0, "Invalid KDA workspace");
            auto workspace = at::empty({int64_t(bytes)},x.options().dtype(at::kByte));
            C10_CUDA_CHECK(kda::cloudsllm_kda_prefill(args,workspace.data_ptr(),bytes,stream()));
        } else C10_CUDA_CHECK(kda::cloudsllm_kda_forward(args,stream()));
        return out_proj(y,output,dst);
    }
    void commit(const Tensor& keep, const Tensor& invalid) {
        C10_CUDA_CHECK(kda::cloudsllm_kda_commit(args,keep.data_ptr<int>(),
                                                 invalid.data_ptr<int>(),stream()));
        journal = q = k = v = Tensor();
        args = {};
    }
};

// Short-span correctness path. At <=2048 visible positions the learned
// indexer selects every causal key. Store compact FP8, expand per TP shard.
struct SparseAttention {
    Tensor qa, qan, qb, kva, kvn, kvb, gate, output, cache;
    std::optional<Retriever> retriever;
    SparseAttention(const Weights& w, const std::string& p) :
        qa(w.get(p+"q_a_proj.weight")), qan(w.get(p+"q_a_layernorm.weight")),
        qb(w.get(p+"q_b_proj.weight",0)), kva(w.get(p+"kv_a_proj_with_mqa.weight")),
        kvn(w.get(p+"kv_a_layernorm.weight")), kvb(w.get(p+"kv_b_proj.weight",0)),
        gate(w.get(p+"g_proj.weight",0)), output(w.get(p+"o_proj.weight",1)) {
        TORCH_CHECK(qb.size(0) == heads*192 && kvb.size(0) == heads*256 &&
                    kva.size(0) == kv_dim && kvn.numel() == latent);
    }
    void reset(int b, int capacity) {
        cache = at::zeros({b,capacity,kv_dim},qa.options().dtype(at::kByte));
    }
    Tensor paged(const Tensor& x, const PagedPool& pool, const Tensor& pages,
                 const Tensor& lengths, int span, Tensor dst, bool verify5) {
        auto latent_q = rms(project(x,qa),qan);
        auto low = project(x,kva);
        auto kv = at::cat({rms(low.narrow(1,0,latent),kvn),low.narrow(1,latent,64)},1);
        auto values = retriever->run(pool,pages,lengths,span,x,latent_q,kv,verify5);
        values.mul_(project(x,gate).sigmoid_());
        return out_proj(values,output,dst);
    }
    Tensor run(const Tensor& x, const Tensor& pos, int span) {
        const int64_t b = pos.size(0), t = pos.size(1);
        auto q = project(rms(project(x,qa),qan),qb).view({b,t,heads,192}).transpose(1,2);
        auto low = project(x,kva);
        auto kv = at::cat({rms(low.narrow(1,0,latent),kvn),low.narrow(1,latent,64)},1);
        auto encoded = kv.clamp(-448.,448.).to(at::kFloat8_e4m3fn).view(at::kByte);
        cache.scatter_(1,pos.unsqueeze(2).expand({b,t,kv_dim}),encoded.view({b,t,kv_dim}));
        auto bank = cache.narrow(1,0,span).view(at::kFloat8_e4m3fn).to(at::kBFloat16);
        auto kvh = project(bank.narrow(-1,0,latent).reshape({b*span,latent}),kvb)
                      .view({b,span,heads,256}).transpose(1,2);
        auto k = at::cat({kvh.narrow(-1,0,128),bank.narrow(-1,latent,64)
                         .unsqueeze(1).expand({b,heads,span,64})},-1);
        auto scores = at::matmul(q,k.transpose(-1,-2)).to(at::kFloat);
        const auto future = at::arange(span,pos.options()).view({1,1,1,span}) >
                            pos.view({b,1,t,1});
        scores.mul_(1.0 / std::sqrt(192.)).masked_fill_(future,-INFINITY);
        auto probs = at::softmax(scores,-1).to(at::kBFloat16);
        auto values = at::matmul(probs,kvh.narrow(-1,128,128))
                          .transpose(1,2).contiguous().view({b*t,heads*128});
        values.mul_(project(x,gate).sigmoid_());
        return project(values,output);
    }
};

struct Layer {
    MixNorm attention, post;
    std::optional<Recurrent> recurrent;
    std::optional<SparseAttention> sparse;
    FeedForward ffn;
    Layer(const Weights& w, int i, const std::string& pre)
        : attention(w,pre+"self_attention_res",pre+"input_layernorm"),
          post(w,pre+"mlp_res",pre+"post_attention_layernorm"), ffn(w,pre,i) {
        if (i % 4 == 3 || i == 92) sparse.emplace(w,pre+"self_attn.");
        else recurrent.emplace(w,pre+"self_attn.");
    }
};
bool tapped(int i) {
    return i == 8 || i == 24 || i == 52 || i == 68 || i == 84 || i == 92;
}
} // namespace

struct Network::Impl {
    std::shared_ptr<Parallel> group;
    std::vector<Layer> layers;
    MixNorm last;
    Tensor embedding, head, lengths, invalid;
    int batch = 0, capacity = 0, pending = 0, state_count = 0;
    std::unique_ptr<PagedPool> pool;
    Tensor slots, pages;
    bool chunked = false;
    unsigned logged3 = 0;
    std::unique_ptr<Shared5> shared5;
    std::unique_ptr<Pipe6> pipe6;
    unsigned logged_pipe6 = 0, logged_decode7 = 0;
    bool decode7_ready = false;
    Impl(const Weights& w,std::shared_ptr<Parallel> g,int n)
        : group(std::move(g)), last(w,"model.output_attn_res","model.norm") {
        TORCH_CHECK(n > 0 && n <= 93 && group && group->rank() == w.rank());
        auto start = std::chrono::steady_clock::now();
        embedding = w.get("model.embed_tokens.weight");
        head = w.get("lm_head.weight");
        TORCH_CHECK(embedding.size(0) == vocab && embedding.size(1) == width &&
                    head.sizes() == embedding.sizes());
        // All ranks must agree on which shapes insert a routing collective.
        static_assert(GateRows::ranks == tp);
        auto gate = GateRows::configured();
        auto code = at::full({1}, gate.code(), head.options().dtype(at::kInt));
        auto modes = group->gather(code).cpu();
        TORCH_CHECK(gate.agreed(std::span<const int>(modes.const_data_ptr<int>(), tp)),
                    "Inconsistent or unsupported CLOUDSLLM_TENSOR_GATE. Use 0, rows4:2048, "
                    "rows4:4096 or rows4:2048,4096 on all eight ranks");
        if (!w.rank() && gate.code())
            std::cerr << "FP32 router row sharding parts=4 mode=" << gate.code() << "\n";
        constexpr std::array names{"WIDE4","PIPE6","SHARED5","FRONT6","FRONT6_AUDIT","KV6","KV6_AUDIT",
                                   "ROUTER7","ROUTER7_AUDIT","MX7","DECODE7","DECODE7_AUDIT","POST7","ENTRY7",
                                   "STRIPE7","TRIM7","HIGH_GRAPH7","GATE7","ROUTER_TC7"};
        static_assert(names.size()<31);
        const bool requested=enabled3("CLOUDSLLM_DECODE7") || enabled3("CLOUDSLLM_GATE7");
        const bool capable=requested && group->multicast3() && decode7::available(w.rank());
        int mode=int(capable)<<names.size();
        for(size_t i=0;i<names.size();++i)
            mode|=int(enabled3((std::string("CLOUDSLLM_")+names[i]).c_str()))<<i;
        auto agreed=group->gather(at::full({1},mode,head.options().dtype(at::kInt))).cpu();
        auto* flags=agreed.const_data_ptr<int>();
        // A single unsupported device forces the whole TP group onto the old path.
        decode7_ready=capable;
        for(int i=0;i<tp;++i) decode7_ready&=bool(flags[i] & (1<<names.size()));
        if (requested && !w.rank()) std::cerr<<"[decode7] available="<<decode7_ready<<"\n";
        for (int i=1;i<tp;++i)
            for(size_t j=0;j<names.size();++j)
                TORCH_CHECK(!((flags[i]^flags[0])&(1<<j)), "Inconsistent CLOUDSLLM_",names[j]," across ranks");
        layers.reserve(n);
        for (int i=0; i<n; ++i) {
            layers.emplace_back(w,i,"model.layers."+std::to_string(i)+".");
            if (!w.rank() && (i % 8 == 0 || i+1 == n)) {
                auto dt = std::chrono::duration<double>(std::chrono::steady_clock::now()-start);
                std::cerr << "Loaded " << i+1 << "/" << n << " after " << dt.count() << " s\n";
            }
        }
    }
};

Network::Network(const Weights& w, std::shared_ptr<Parallel> g, int layers)
    : impl_(std::make_unique<Impl>(w,std::move(g),layers)) {}
Network::~Network() = default;
void Network::chunked(bool enable) { impl_->chunked=enable; }
void Network::reset(int batch, int capacity) {
    auto& m = *impl_;
    TORCH_CHECK(!m.pool && batch > 0 && batch <= 48 && capacity > 0 && capacity <= 2048,
                "Short-span probe requires B <= 48 and capacity <= 2048");
    m.batch = batch; m.capacity = capacity; m.pending = 0;
    auto options = m.head.options().dtype(at::kInt);
    m.lengths = at::zeros({batch},options);
    m.invalid = at::zeros({1},options);
    for (auto& layer : m.layers) {
        if (layer.recurrent) layer.recurrent->reset(batch);
        else layer.sparse->reset(batch,capacity);
    }
}
void Network::enable_paged(const Weights& w, int pages, int states) {
    auto& m = *impl_;
    TORCH_CHECK(!m.pending && !m.pool && states >= 1 && states <= 240 &&
                w.rank() == m.group->rank());
    m.state_count = states;
    m.batch = 0;
    m.invalid = at::zeros({1},m.head.options().dtype(at::kInt));
    int number = 0;
    for (size_t i=0; i<m.layers.size(); ++i) {
        auto& l = m.layers[i];
        if (l.recurrent) l.recurrent->reset(states);
        else {
            l.sparse->cache = Tensor();
            l.sparse->retriever.emplace(w,i,number++);
        }
    }
    TORCH_CHECK(number > 0, "Need at least one DSA layer");
    m.pool = std::make_unique<PagedPool>(pages,number,m.group);
}

void Network::select(Tensor slots, Tensor pages, Tensor lengths) {
    auto& m = *impl_;
    TORCH_CHECK(!m.pending && m.pool, "No pool or outstanding verification");
    for (auto& a : {slots,pages,lengths}) {
        check_data(m.group->rank(),a);
        TORCH_CHECK(a.scalar_type() == at::kInt);
    }
    TORCH_CHECK(slots.dim()==1 && slots.numel() <= std::min(m.state_count,48) &&
                lengths.sizes()==slots.sizes() && pages.dim()==2 &&
                pages.size(0)==slots.numel() && pages.size(1)<=16384);
    // Reject duplicate physical slots. Two writers may never own one recurrent state.
    auto sorted = std::get<0>(slots.sort());
    auto valid = ((slots>=0)&(slots<m.state_count)&(lengths>=0)).all();
    if (slots.numel()>1)
        valid = valid & (sorted.slice(0,1) > sorted.narrow(0,0,slots.numel()-1)).all();
    at::_assert_async(valid,"Invalid KDA slot or length");
    m.batch = slots.numel();
    m.capacity = pages.size(1)*64;
    m.slots = slots;
    m.pages = pages;
    m.lengths = lengths;
}

void Network::transfer(const Tensor& pages,int host_pages,bool restore) {
    TORCH_CHECK(impl_->pool && !impl_->pending);
    impl_->pool->transfer(pages,host_pages,restore);
}

void Network::clear(int slot) {
    auto& m = *impl_;
    TORCH_CHECK(!m.pending && slot >= 0 && slot < m.state_count);
    for (auto& l : m.layers) if (l.recurrent) {
        l.recurrent->state[slot].zero_();
        l.recurrent->history[slot].zero_();
    }
}
void Network::checkpoint(int slot,unsigned char* host,bool load) {
    auto& m=*impl_;
    TORCH_CHECK(!m.pending && m.layers.size()==93 && slot>=0 && slot<m.state_count);
    size_t offset=0;
    auto move=[&](Tensor& tensor) {
        auto row=tensor[slot];
        TORCH_CHECK(row.is_contiguous() && offset+row.nbytes()<=Checkpoints::target_bytes);
        void *cpu=host+offset,*gpu=row.mutable_data_ptr();
        C10_CUDA_CHECK(cudaMemcpyAsync(load?gpu:cpu,load?cpu:gpu,row.nbytes(),
                      load?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost,stream()));
        offset+=row.nbytes();
    };
    for (auto& layer:m.layers) if (layer.recurrent) {
        move(layer.recurrent->state);
        move(layer.recurrent->history);
    }
    TORCH_CHECK(offset==Checkpoints::target_bytes);
}

void Network::copy_state(int source, int target) {
    auto& m = *impl_;
    TORCH_CHECK(!m.pending && source >= 0 && source < m.state_count &&
                target >= 0 && target < m.state_count);
    for (auto& l : m.layers) if (l.recurrent) {
        l.recurrent->state[target].copy_(l.recurrent->state[source]);
        l.recurrent->history[target].copy_(l.recurrent->history[source]);
    }
}
std::pair<Tensor,Tensor> Network::forward(Tensor ids, int span, bool verify,
                                         bool features, bool last_only) {
    auto& m = *impl_;
    check_data(m.group->rank(),ids);
    TORCH_CHECK(m.batch && !m.pending && ids.dim() == 2 && ids.size(0) == m.batch &&
                ids.scalar_type() == at::kLong, "Call reset or commit before forward");
    int b = m.batch, t = ids.size(1);
    TORCH_CHECK(t > 0 && span >= t && span <= m.capacity && (!verify || t <= 5));
    TORCH_CHECK(!features || m.layers.size() == 93, "Features require all target layers");
    TORCH_CHECK(b*t <= 16384);
    at::_assert_async((m.lengths <= span-t).all(), "Step exceeds visible span");
    Tensor positions;
    if (!m.pool) positions = m.lengths.unsqueeze(1) + at::arange(t,ids.options());
    auto partial = m.embedding.index_select(0,ids.flatten());
    const bool wide=!verify && b==1 && (t==8192 || t==16384) && enabled3("CLOUDSLLM_WIDE4");
    const bool bulk=wide || (!verify && (b*t==2048 || b*t==4096));
    const auto* mix=std::getenv("CLOUDSLLM_MIX3");
    TORCH_CHECK(!mix || !std::strcmp(mix,"0") || !std::strcmp(mix,"1") || !std::strcmp(mix,"2"),
                "CLOUDSLLM_MIX3 expects 0, 1, or 2");
    const bool fast_mix=mix && (*mix=='1' || (bulk && *mix=='2'));
    const bool shard_ffn=bulk && enabled3("CLOUDSLLM_TAIL3");
    const bool nvls=wide && shard_ffn && fast_mix && enabled3("CLOUDSLLM_REDUCE4");
    const bool gate7=enabled3("CLOUDSLLM_GATE7");
    const auto dec=decode7::select(b,t,verify,bool(m.pool),
                                  m.decode7_ready && (gate7 || enabled3("CLOUDSLLM_DECODE7")),gate7);
    const bool tree_shape=verify && t==5 && b>=30 && b<=48 && m.pool && !fast_mix;
    const bool post7=tree_shape && enabled3("CLOUDSLLM_POST7");
    const bool entry7=tree_shape && enabled3("CLOUDSLLM_ENTRY7");
    auto base_mix=fast_mix ? MixPath::fused : MixPath::base;
    auto input_mix=entry7 ? MixPath::tree : base_mix;
    auto post_mix=post7 ? MixPath::tree : base_mix;
    const bool audit=dec.active() && enabled3("CLOUDSLLM_DECODE7_AUDIT");
    Tensor stage;
    std::vector<Tensor> differences;
    auto buffer=[&](int offset) {
        return m.group->storage3().narrow(0,offset,dec.rows*width).view({dec.rows,width});
    };
    Tensor alternate, raw_audit;
    if(dec.active()) {
        stage=buffer(dec.offset(0));
        if(dec.gate) alternate=buffer(dec.offset(1));
        if(audit) {
            if(dec.gate) raw_audit=buffer(decode7::audit_offset);
            cudaStreamCaptureStatus status;
            C10_CUDA_CHECK(cudaStreamIsCapturing(stream(),&status));
            TORCH_CHECK(status==cudaStreamCaptureStatusNone,"DECODE7_AUDIT requires eager verification");
        }
    }
    Pipe6* pipe=nullptr;
    if(nvls) {
        TORCH_CHECK(arena3(*m.group).supports(t));
        stage=m.group->storage3().narrow(0,0,t*width).view({t,width});
        // The tile count changes the collective sequence. Only switch
        // between eager forwards, identically on all ranks.
        if(enabled3("CLOUDSLLM_PIPE6"))
            C10_CUDA_CHECK(Pipe6::acquire(m.pipe6,stream(),pipe));
    }
    Shared5* lane=nullptr;
#ifdef CLOUDSLLM_USE_FLASHINFER
    // Read the switch on every eager forward. Never allocate a stream or
    // enqueue a cross-stream wait while capturing a graph.
    if(wide && shard_ffn && enabled3("CLOUDSLLM_SHARED5") && m.layers.size()>1) {
        const auto* precision=std::getenv("CLOUDSLLM_FI_PRECISION");
        if(precision && !std::strcmp(precision,"k31") && m.layers[1].ffn.routed->fp32_latent()) {
            cudaStreamCaptureStatus status;
            C10_CUDA_CHECK(cudaStreamIsCapturing(stream(),&status));
            if(status==cudaStreamCaptureStatusNone) {
                if(!m.shared5) m.shared5=Shared5::create();
                lane=m.shared5.get();
            }
        }
    }
#endif
    int nsolo=0, nfused=0, ntail=0, npiped=0;
    timing::mark(timing::Stage::inputs);
    std::vector<Tensor> blocks, taps;
    for (size_t i=0; i<m.layers.size(); ++i) {
        auto& l = m.layers[i];
        Tensor tap;
        matched::boundary("layer",i);
        auto normed = l.attention.run(blocks,partial,input_mix,features && tapped(i) ? &tap : nullptr);
        nsolo+=fast_mix && !blocks.empty();
        if (tap.defined()) taps.push_back(tap);
        timing::mark(timing::Stage::residual);
        matched::boundary("attn_core",l.recurrent?0:1);
        // Decode snapshots are cloned below. Wide prefill leaves the eight
        // boundary projections on NCCL, as their results outlive the stage.
        const bool direct=dec.direct(i);
        Tensor dst;
        if(direct) dst=dec.gate && i%2 ? alternate : stage;
        else if(nvls && i%12!=0 && (l.recurrent || m.pool)) dst=stage;
        auto attention = l.recurrent ? l.recurrent->run(normed,b,t,verify,m.slots,m.chunked,dst)
            : m.pool ? l.sparse->paged(normed,*m.pool,m.pages,m.lengths,span,dst,verify && t==5)
                     : l.sparse->run(normed,positions,span);
        matched::boundary("attn_core_end",attention.size(0));
        timing::mark(l.recurrent?timing::Stage::kda:timing::Stage::attention);
        const bool piped=pipe && dst.defined();
        Tensor reference, prior;
        if(dst.defined()) {
            TORCH_CHECK(attention.data_ptr()==dst.data_ptr());
            if(direct) {
                if(audit) {
                    reference=attention.clone();
                    m.group->reduce(reference);
                    prior=partial;
                }
                C10_CUDA_CHECK(decode7::pull(arena3(*m.group),dec,m.group->rank(),stream(),
                                             i,dec.add(i)?ptr(partial):nullptr,audit));
            } else if(!piped) C10_CUDA_CHECK(reduce4::sum(ptr(stage),static_cast<bf*>(m.group->multicast3()),
                                                    t,m.group->rank(),7,nullptr,nullptr,stream()));
        } else m.group->reduce(attention);
        if(!piped) timing::mark(timing::Stage::reduce);
        Tensor post;
        if (direct && dec.gate) {
            // The pull already added the previous prefix in BF16 inside a
            // block. Save only live boundary prefixes before the slot wraps.
            if(i%12==0) blocks.push_back(i ? partial.clone() : partial);
            partial=attention;
            matched::boundary("ffn");
            post=l.post.run(blocks,partial,post_mix);
            nsolo+=fast_mix;
        } else if (i % 12 == 0) {
            blocks.push_back(partial);
            partial = direct ? attention.clone() : attention;
            matched::boundary("ffn");
            post=l.post.run(blocks,partial,post_mix);
            nsolo+=fast_mix;
        } else if(fast_mix) {
            auto next=at::empty_like(partial);
            if(piped) {
                auto a=l.post.inputs(blocks,partial,post);
                // Charge only exposed waits to reduce. The first post tile
                // opens the FFN boundary; FeedForward::run closes the last mix.
                auto trace=[](Pipe6::Mark mark) {
                    timing::mark(mark==Pipe6::Mark::mixed ? timing::Stage::residual : timing::Stage::reduce);
                    if(mark==Pipe6::Mark::first_ready) matched::boundary("ffn");
                };
                C10_CUDA_CHECK(pipe->run(ptr(stage),static_cast<bf*>(m.group->multicast3()),t,
                                         m.group->rank(),a,ptr(next),stream(),trace));
                ++npiped;
            } else {
                matched::boundary("ffn");
                post=l.post.run(blocks,partial,MixPath::fused,nullptr,&attention,&next);
            }
            partial=std::move(next);
            ++nfused;
        } else {
            partial=partial+attention;
            matched::boundary("ffn");
            post=l.post.run(blocks,partial,post_mix);
        }
        if(audit && direct) {
            auto expected=i%12==0 ? reference : prior+reference;
            auto expected_post=l.post.run(blocks,expected,base_mix);
            for (auto [a,z]:{std::pair{dec.gate?raw_audit:attention,reference},std::pair{partial,expected},
                             std::pair{post,expected_post}}) {
                auto ref=z.to(at::kFloat);
                auto delta=a.to(at::kFloat)-ref;
                differences.push_back(at::stack({a.view(at::kShort).ne(z.view(at::kShort)).sum().to(at::kFloat),
                                      delta.abs().max(),delta.square().sum(),ref.square().sum()}));
            }
        }
        const bool use_tail=shard_ffn && l.ffn.routed.has_value();
        auto feed=l.ffn.run(post,*m.group,use_tail?&partial:nullptr,wide,use_tail?lane:nullptr,
                            verify && t==5);
        matched::boundary("ffn_core_end",feed.size(0));
        if(use_tail) {
            // Each 12-layer snapshot must survive future writes to the
            // one symmetric output slot. Only snapshots require a copy.
            partial=(i+1)%12==0 ? feed.clone() : std::move(feed);
            ++ntail;
        } else partial.add_(feed);
        matched::boundary("layer_end",i);
        timing::mark(timing::Stage::projection);
    }
    if(dec.active()) {
        auto bit=1u<<(b-30);
        if(!m.group->rank() && (audit || !(m.logged_decode7 & bit))) {
            m.logged_decode7|=bit;
            std::cerr<<"[decode7] B="<<b<<" direct="<<m.layers.size()
                     <<" snapshots="<<(m.layers.size()+11)/12<<" post7="<<post7<<" entry7="<<entry7<<" gate7="<<dec.gate<<" audit="<<audit<<"\n";
        }
        if(audit) {
            auto rows=at::stack(differences).view({-1,3,4});
            // Inspect all ranks together; no rank-local early exit in a collective.
            auto stats=m.group->gather(rows).reshape({-1,3,4}).cpu();
            TORCH_CHECK(at::isfinite(stats).all().item<bool>(),"nonfinite DECODE7 audit");
            if(!m.group->rank()) {
                for (int j=0;j<3;++j) {
                    auto stage=stats.select(1,j);
                    auto sum=stage.sum(0);
                    std::cerr<<"[decode7] B="<<b<<" stage="<<j
                             <<" bitdiff="<<sum[0].item<int64_t>()
                             <<" max="<<stage.select(1,1).max().item<float>()
                             <<" rel="<<at::sqrt(sum[2]/sum[3].clamp_min(1.e-20)).item<float>()<<"\n";
                }
            }
        }
    }
    if(npiped && !m.group->rank()) {
        const unsigned bit=t==16384 ? 2u : 1u;
        if(!(m.logged_pipe6&bit)) {
            m.logged_pipe6|=bit;
            std::cerr<<"[pipe6] T="<<t<<" tile="<<reduce4::tile_rows<<" overlapped_layers="<<npiped<<"\n";
        }
    }
    if(lane && !m.group->rank()) {
        const unsigned bit=t==16384 ? 2u : 1u;
        if(!(lane->logged&bit)) {
            lane->logged|=bit;
            std::cerr<<"[shared5] T="<<t<<" overlapped_layers="<<ntail<<" fence=1\n";
        }
    }
    if (last_only && t > 1) {
        auto select = [b,t](Tensor& x) { x = x.view({b,t,width}).select(1,t-1).contiguous(); };
        select(partial);
        for (auto& x : blocks) select(x);
    }
    auto hidden = m.last.run(blocks,partial,base_mix);
    nsolo+=fast_mix;
    if((fast_mix || shard_ffn) && !m.group->rank()) {
        unsigned shape=wide ? (t==8192?4u:5u) : verify ? 3u : b*t==2048 ? 1u : b*t==4096 ? 2u : 0u;
        unsigned bit=1u<<(shape+6u*unsigned(fast_mix)+12u*unsigned(shard_ffn));
        if(!(m.logged3&bit)) {
            m.logged3|=bit;
            std::cerr<<"[residual3] B="<<b<<" T="<<t<<" verify="<<verify
                     <<" nvls="<<nvls<<" mix="<<nsolo<<" fused_add="<<nfused<<" ffn_shards="<<ntail<<"\n";
        }
    }
    auto rows = last_only ? 1 : t;
    constexpr int shard = vocab/tp;
    auto logits = m.group->gather(project(hidden,m.head.narrow(0,m.group->rank()*shard,shard)))
                     .transpose(0,1).contiguous().view({b,rows,vocab});
    if (verify) m.pending = t;
    else m.lengths.add_(t);
    auto aux = features ? at::stack(taps,1).view({b,t,6,width}) : at::empty({0},hidden.options());
    timing::mark(timing::Stage::head);
    return {logits,aux};
}
void Network::commit(Tensor keep) {
    auto& m = *impl_;
    check_data(m.group->rank(),keep);
    TORCH_CHECK(m.pending && keep.dim() == 1 && keep.size(0) == m.batch &&
                keep.scalar_type() == at::kInt);
    for (auto& l : m.layers) if (l.recurrent) l.recurrent->commit(keep,m.invalid);
    m.lengths.add_(at::where((keep >= 0) & (keep <= m.pending),keep,0));
    m.pending = 0;
}
Tensor Network::lengths() const { return impl_->lengths; }
Tensor Network::error() const { return impl_->invalid; }
Tensor Network::embed() const { return impl_->embedding; }
Tensor Network::head() const { return impl_->head; }

} // namespace cloudsllm
