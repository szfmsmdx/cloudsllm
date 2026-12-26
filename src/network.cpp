#include "cloudsllm/network.hpp"
#include "cloudsllm/reduce.hpp"
#include "cloudsllm/ffn_rows.hpp"
#include "cloudsllm/checkpoint.hpp"
#include <cstdlib>
#include "cloudsllm/paged.hpp"
#include "cloudsllm/experts.hpp"
#include "cloudsllm/gate_rows.hpp"
#include "cloudsllm/decode_gate.hpp"
#include "cloudsllm/kda.cuh"
#include "cloudsllm/kda_opt.hpp"
#include "cloudsllm/kda_prefill.cuh"
#include "cloudsllm/ops.cuh"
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
    int rank;
    int ffn_rows = 0;
    ~Impl() { if (comm) ncclCommDestroy(comm); }
};
Parallel::Parallel(const std::string& id, int rank) : impl_(std::make_unique<Impl>()) {
    ncclUniqueId key;
    TORCH_CHECK(id.size() == sizeof(key.internal) && rank >= 0 && rank < tp);
    std::memcpy(key.internal, id.data(), id.size());
    impl_->rank = rank;
    check(ncclCommInitRank(&impl_->comm, tp, key, rank));
    // One control collective at startup, even for ranks with no setting.
    // A mismatched rank must not silently choose a different collective.
    impl_->ffn_rows = ffn::parse_rows(std::getenv("CLOUDSLLM_FFN_RS"));
    auto opts = at::TensorOptions().device(at::kCUDA,rank).dtype(at::kInt);
    auto modes = gather(at::full({1},impl_->ffn_rows,opts)).cpu();
    auto values = modes.const_data_ptr<int>();
    for (int i=0; i<tp; ++i)
        TORCH_CHECK(impl_->ffn_rows>=0 && values[i]==impl_->ffn_rows,
                    "Set CLOUDSLLM_FFN_RS identically on all ranks to 0 or a subset of 240,2048,4096");
    if (!rank && impl_->ffn_rows)
        std::cerr << "FFN reduce-scatter rows=" << std::getenv("CLOUDSLLM_FFN_RS") << "\n";
    if (auto* size=std::getenv("CLOUDSLLM_PEER_MIB")) {
        int mib=std::stoi(size);
        TORCH_CHECK(mib>=0 && mib<=1024);
        if (mib) {
            impl_->peer=PeerReduce::create(*this,size_t(mib)<<20);
            if (!rank) std::cerr<<"Peer reduce enabled="<<bool(impl_->peer)<<" cap_mib="<<mib<<"\n";
        }
    }
}
Parallel::~Parallel() = default;
int Parallel::rank() const { return impl_->rank; }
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

bool Parallel::shard_ffn(std::int64_t rows) const {
    return impl_->ffn_rows & ffn::row_bit(rows);
}
Tensor Parallel::reduce_scatter(Tensor& x) const {
    check_data(rank(),x);
    TORCH_CHECK(x.dim() >= 2 && x.size(0) == tp);
    auto local = x.select(0,rank());
    check(ncclReduceScatter(x.const_data_ptr(), local.mutable_data_ptr(), local.numel(),
                            nccl_type(x.scalar_type()), ncclSum, impl_->comm, stream()));
    return local;
}
void Parallel::gather_into(Tensor& x) const {
    check_data(rank(),x);
    TORCH_CHECK(x.dim() >= 2 && x.size(0) == tp);
    auto local = x.select(0,rank());
    check(ncclAllGather(local.const_data_ptr(), x.mutable_data_ptr(), local.numel(),
                        nccl_type(x.scalar_type()), impl_->comm, stream()));
}

namespace ffn {
Tensor combine(const Parallel& group, const Tensor& out, const Tensor& shared,
               const Tensor& norm, const Tensor& expand, bool shard) {
    if (!shard) {
        // One collective. FP32 routed sums and partial shared outputs have
        // different row widths, so use a flat buffer rather than row padding.
        auto flat = at::cat({out.flatten(),shared.flatten().to(at::kFloat)});
        group.reduce(flat);
        timing::mark(timing::Stage::reduce);
        auto reduced = flat.narrow(0,0,out.numel()).view_as(out);
        auto common = flat.narrow(0,out.numel(),shared.numel()).view_as(shared);
        return project(rms(reduced,norm),expand).add_(common.to(at::kBFloat16));
    }
    const auto tokens = out.size(0);
    if (timing::active) timing::sample_ffn_scatter();
    TORCH_CHECK(group.shard_ffn(tokens) && tokens%tp==0 && out.dim()==2 && shared.dim()==2 &&
                out.size(1)==3584 && shared.size(0)==tokens && shared.size(1)==width &&
                out.scalar_type()==at::kFloat && shared.scalar_type()==at::kBFloat16 &&
                norm.numel()==3584 && expand.sizes()==at::IntArrayRef({width,3584}));
    check_data(group.rank(),out);
    check_data(group.rank(),shared);
    const auto rows = tokens / tp;
    const auto routed = out.numel() / tp, common = shared.numel() / tp;
    // Rank-major blocks: all routed rows for this rank, then the matching
    // shared rows. Convert directly into the packed FP32 destination.
    auto send = at::empty({tp,routed+common},out.options());
    send.narrow(1,0,routed).copy_(out.view({tp,routed}));
    send.narrow(1,routed,common).copy_(shared.view({tp,common}));
    auto local = group.reduce_scatter(send);
    timing::mark(timing::Stage::reduce);

    auto reduced = local.narrow(0,0,routed).view({rows,-1});
    auto residual = local.narrow(0,routed,common).view({rows,width});
    auto result = at::empty({tp,rows,width},shared.options());
    auto mine = result.select(0,group.rank());
    at::mm_out(mine,rms(reduced,norm),expand.t());
    // Match both BF16 casts before the add. Bias fusion changes rounding.
    mine.add_(residual.to(at::kBFloat16));
    timing::mark(timing::Stage::projection);
    group.gather_into(result);
    timing::mark(timing::Stage::reduce);
    return result.view_as(shared);
}
} // namespace ffn

namespace {
struct MixNorm {
    Tensor query, gamma;
    MixNorm(const Weights& w, const std::string& pre, const std::string& norm)
        : query(w.get(pre+"_proj.weight").flatten().to(at::kFloat) *
                w.get(pre+"_norm.weight").to(at::kFloat)), gamma(w.get(norm+".weight")) {
        TORCH_CHECK(query.numel() == width && gamma.numel() == width);
    }
    Tensor run(const std::vector<Tensor>& completed, const Tensor& partial,
               Tensor* tap = nullptr) const {
        ops::Mix a{};
        TORCH_CHECK(completed.size() <= 8 && partial.size(1) == width);
        for (auto& x : completed) a.residual[a.count++] = ptr(x);
        a.residual[a.count++] = ptr(partial);
        a.query = query.data_ptr<float>();
        a.gamma = ptr(gamma);
        auto out = at::empty_like(partial);
        a.normalized = ptr(out);
        if (tap) {
            *tap = at::empty_like(partial);
            a.mixed = ptr(*tap);
        }
        C10_CUDA_CHECK(ops::mix_norm(a, partial.size(0), stream()));
        return out;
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
    Tensor run(const Tensor& x, const Parallel& group, bool verify_five) const {
        timing::mark(timing::Stage::residual);
        auto gu = project(x,gate_up);
        auto act = at::empty({x.size(0),down.size(1)},x.options());
        C10_CUDA_CHECK(ops::situ(ptr(gu),ptr(act),act.size(0),act.size(1),stream()));
        auto shared = project(act,down);
        if (!routed) {
            group.reduce(shared);
            return shared;
        }
#ifdef CLOUDSLLM_USE_FLASHINFER
        auto out = routed->forward(group,x,routed->fp32_latent()
            ? at::mm(x,reduce_in.t(),at::kFloat) : project(x,reduce_in),verify_five);
#else
        auto out = routed->forward(group,x,project(x,reduce_in),verify_five);
#endif
        timing::mark(timing::Stage::experts);
        return ffn::combine(group,out,shared,norm,expand,group.shard_ffn(out.size(0)));
    }
};

struct Recurrent {
    Tensor qkvg, f_a, f_b, beta, output, conv, decay, bias, norm;
    Tensor state, history, q, k, v, journal;
    kda::Arguments args{};
    kda::Options opt = kda::Options::configured();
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
    }
    void reset(int b) {
        state = at::zeros({b,heads,128,128},conv.options());
        history = at::zeros({b,3,3,heads,128},qkvg.options());
    }
    Tensor run(const Tensor& x, int b, int t, bool verify, const Tensor& slots, bool chunked) {
        const bool packed = opt.prefill(chunked,verify,b,t,heads);
        auto z = project(x,qkvg).view({b*t,4,heads*128});
        if (!packed) z = z.transpose(0,1).contiguous();
        const auto* raw = ptr(z);
        const int64_t stride = int64_t(packed ? 1 : b*t) * heads * 128;
        auto f = project(project(x,f_a),f_b);
        auto logits = project(x,beta);
        auto y = at::empty_like(f);
        if (verify) {
            q = z[0]; k = z[1]; v = z[2];
            journal = at::empty({b,t,heads,3,128},state.options());
        }
        args = {raw,raw+stride,raw+2*stride,ptr(f),raw+3*stride,ptr(logits),
                conv.data_ptr<float>(),decay.data_ptr<float>(),bias.data_ptr<float>(),
                norm.data_ptr<float>(),state.data_ptr<float>(),ptr(history),ptr(y),
                verify ? journal.data_ptr<float>() : nullptr,b,t,heads,slots.defined() ? slots.const_data_ptr<int>() : nullptr};
        if (chunked && !verify && t >= 64) {
            auto bytes = kda::cloudsllm_kda_workspace(b,t,heads);
            TORCH_CHECK(bytes>0, "Invalid KDA workspace");
            auto workspace = at::empty({int64_t(bytes)},x.options().dtype(at::kByte));
            auto launch = packed ? kda::cloudsllm_kda_packed : kda::cloudsllm_kda_prefill;
            C10_CUDA_CHECK(launch(args,workspace.data_ptr(),bytes,stream()));
        } else {
            auto launch = opt.verify(verify,b,t,heads) ? kda::cloudsllm_kda_verify5
                                                       : kda::cloudsllm_kda_forward;
            C10_CUDA_CHECK(launch(args,stream()));
        }
        return project(y,output);
    }
    void commit(const Tensor& keep, const Tensor& invalid) {
        auto launch = opt.commit(args.batch,args.steps,args.heads) ? kda::cloudsllm_kda_replay4
                                                                     : kda::cloudsllm_kda_commit;
        C10_CUDA_CHECK(launch(args,keep.data_ptr<int>(),invalid.data_ptr<int>(),stream()));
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
                 const Tensor& lengths, int span) {
        auto latent_q = rms(project(x,qa),qan);
        auto low = project(x,kva);
        auto kv = at::cat({rms(low.narrow(1,0,latent),kvn),low.narrow(1,latent,64)},1);
        auto values = retriever->run(pool,pages,lengths,span,x,latent_q,kv);
        values.mul_(project(x,gate).sigmoid_());
        return project(values,output);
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
        const auto decode = DecodeGate::configured();
        auto setting = at::full({1},decode.code(),head.options().dtype(at::kLong));
        auto selections = group->gather(setting).cpu();
        TORCH_CHECK(decode.agreed({selections.const_data_ptr<std::int64_t>(),tp}),
                    "Inconsistent or unsupported CLOUDSLLM_DECODE_GATE. Supply one identical "
                    "list of 5*B rows on all eight ranks, e.g. rows4:240 or 0");
        if (!w.rank() && decode.code())
            std::cerr << "FP32 verify gate " << std::getenv("CLOUDSLLM_DECODE_GATE") << "\n";
        auto kda_opt = kda::Options::configured();
        TORCH_CHECK(kda_opt.mask >= 0, "CLOUDSLLM_KDA_OPT must be 0 or a comma-separated "
                                      "subset of prefill,verify,commit");
        if (!w.rank() && kda_opt.mask)
            std::cerr << "Optional KDA mode mask=" << kda_opt.mask << "\n";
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
    timing::mark(timing::Stage::inputs);
    std::vector<Tensor> blocks, taps;
    for (size_t i=0; i<m.layers.size(); ++i) {
        auto& l = m.layers[i];
        Tensor tap;
        auto normed = l.attention.run(blocks,partial,features && tapped(i) ? &tap : nullptr);
        if (tap.defined()) taps.push_back(tap);
        timing::mark(timing::Stage::residual);
        auto attention = l.recurrent ? l.recurrent->run(normed,b,t,verify,m.slots,m.chunked)
            : m.pool ? l.sparse->paged(normed,*m.pool,m.pages,m.lengths,span)
                     : l.sparse->run(normed,positions,span);
        timing::mark(l.recurrent?timing::Stage::kda:timing::Stage::attention);
        m.group->reduce(attention);
        timing::mark(timing::Stage::reduce);
        if (i % 12 == 0) {
            blocks.push_back(partial);
            partial = attention;
        } else partial = partial + attention;
        auto feed = l.ffn.run(l.post.run(blocks,partial),*m.group,verify && t==5);
        partial.add_(feed);
        timing::mark(timing::Stage::projection);
    }
    if (last_only && t > 1) {
        auto select = [b,t](Tensor& x) { x = x.view({b,t,width}).select(1,t-1).contiguous(); };
        select(partial);
        for (auto& x : blocks) select(x);
    }
    auto hidden = m.last.run(blocks,partial);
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
