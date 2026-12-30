#include "cloudsllm/experts.hpp"
#include "cloudsllm/gate_rows.hpp"
#include "router3.hpp"
#include "cloudsllm/network.hpp"
#include "cloudsllm/moe.cuh"
#include "cloudsllm/weights.hpp"
#ifdef CLOUDSLLM_USE_FLASHINFER
#include "fi_native.hpp"
#endif

#include <ATen/ATen.h>
#include "cloudsllm/timing.hpp"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

namespace cloudsllm {
namespace {
constexpr int width = 7168;
constexpr int local = moe::experts / 2;
constexpr int inner = moe::intermediate / 4;
constexpr int chunk = 16;
constexpr int tile = moe::max_wide_tokens;
constexpr int matrix = inner * moe::hidden;
static_assert(local % chunk == 0);

void check(cudaError_t status) {
    TORCH_CHECK(status == cudaSuccess, "MoE: ", cudaGetErrorString(status));
}

bool enabled6(const char* key) {
    auto* v=std::getenv(key);
    return v && !std::strcmp(v,"1");
}

// Read on the eligible calls only, so a paired replay can switch back to
// the exact same rows4 control without reloading the checkpoint.
int router3_mode() {
    const auto* v = std::getenv("CLOUDSLLM_ROUTER3");
    if (!v || !*v || !std::strcmp(v,"0")) return 0;
    if (!std::strcmp(v,"1")) return 1;
    if (!std::strcmp(v,"2")) return 2;
    TORCH_CHECK(false, "CLOUDSLLM_ROUTER3 expects 0, 1, or 2");
}

struct Routes {
    at::Tensor ids, weights;
};

Routes reference_routes(const at::Tensor& scores, const at::Tensor& bias) {
    // Bias affects expert selection, not the uncorrected routing weights.
    auto ids = std::get<1>((scores + bias).topk(moe::topk, -1, true, true));
    auto mixing = scores.gather(1, ids);
    mixing.div_(mixing.sum(1, true));
    return {ids, mixing};
}

Routes fused_routes(const at::Tensor& scores,const at::Tensor& bias,cudaStream_t stream) {
    const auto count=scores.size(0);
    Routes routes;
    routes.ids=at::empty({count,moe::topk},scores.options().dtype(at::kLong));
    routes.weights=at::empty({count,moe::topk},scores.options());
    check(cloudsllm_router3(count,scores.const_data_ptr<float>(),bias.const_data_ptr<float>(),
        routes.weights.data_ptr<float>(),routes.ids.data_ptr<int64_t>(),stream));
    return routes;
}

Routes gather_routes(const Parallel& group, const Routes& local_routes, int64_t tokens) {
    // Expert IDs 0..895 are exact in FP32. Rows4 gathers two copies,
    // rows8 gathers one. In both cases the first T rows are in token order.
    auto routes = at::cat({local_routes.ids.to(at::kFloat), local_routes.weights}, 1);
    auto all = group.gather(routes).view({-1, 2*moe::topk}).narrow(0, 0, tokens);
    return {all.narrow(1, 0, moe::topk).to(at::kLong).contiguous(),
            all.narrow(1, moe::topk, moe::topk).contiguous()};
}

// Diagnose only: compare the two accumulation orders at exactly the same
// rows. Report expert-set differences separately from changes in rank order.
void audit_projection(const Parallel& group,const at::Tensor& x,const at::Tensor& gate,
                 const at::Tensor& bias,const Routes& got) {
    auto scores=at::mm(x.to(at::kFloat),gate.t()).sigmoid_();
    auto ref=reference_routes(scores,bias);
    auto dense=[&](const Routes& r) {
        return at::zeros_like(scores).scatter_(1,r.ids,r.weights);
    };
    const auto diff=(dense(ref)-dense(got)).abs().sum(1);
    auto err=at::stack({got.ids.ne(ref.ids).sum().to(at::kFloat),
                        std::get<0>(got.ids.sort(-1)).ne(std::get<0>(ref.ids.sort(-1))).any(1).sum().to(at::kFloat),
                        diff.sum(),diff.max(),at::isfinite(diff).logical_not().sum().to(at::kFloat)});
    auto all=group.gather(err).view({8,5}).cpu().contiguous();
    struct Acc { int layers=0; double order=0,sets=0,l1=0; float peak=0; };
    // Wide calls partition the input across ranks. Small verifies replicate
    // every row, so count the same set only once. Keep per-shape counters.
    const bool replicated=router7_rows(x.size(0));
    static thread_local Acc totals[51];
    auto& a=totals[replicated ? 2+x.size(0)/5 : int(x.size(0)==2048)];
    auto ptr=all.const_data_ptr<float>();
    for(int r=0;r<8;r++,ptr+=5) {
        TORCH_CHECK(!ptr[4],"nonfinite gate projection");
        if(replicated && r!=0) continue;
        a.order+=ptr[0]; a.sets+=ptr[1]; a.l1+=ptr[2]; a.peak=std::max(a.peak,ptr[3]);
    }
    if(++a.layers%92==0 && !group.rank()) {
        auto n=x.size(0)*(replicated ? 1 : 8);
        auto rows=a.layers*n;
        std::cerr<<(replicated ? "[router_tc7]" : "[gate4]")<<" T="<<n
                 <<" rows="<<rows<<" changed_order_ids="<<a.order
                 <<" changed_sets="<<a.sets<<" mean_l1="<<a.l1/rows<<" peak_l1="<<a.peak<<"\n";
    }
}

// Diagnostic only. Compare routes immediately before applying the EP offset.
void check_routes(const Parallel& group, const char* tag, int mode, int64_t tokens,
                  const Routes& wanted, const Routes& actual) {
    auto errors = at::stack({actual.ids.ne(wanted.ids).sum(),
                             actual.weights.view(at::kInt).ne(wanted.weights.view(at::kInt)).sum(),
                             at::isfinite(actual.weights).logical_not().sum()});
    // Fail every rank together, rather than leaving a peer in a collective.
    auto total = group.gather(errors).sum(0, false).cpu().contiguous();
    const auto* p = total.const_data_ptr<int64_t>();
    TORCH_CHECK(!p[0] && !p[1] && !p[2], tag, " audit failed: mode=", mode,
        " tokens=", tokens, " id_mismatch=", p[0], " weight_mismatch=", p[1],
        " nonfinite=", p[2]);
}

void audit_router3(const Parallel& group, int mode, const at::Tensor& x,
                   const at::Tensor& gate, const at::Tensor& bias, const Routes& actual) {
    const auto [start,count] = GateRows::configured().slice(x.size(0), group.rank());
    auto input = x.narrow(0, start, count).to(at::kFloat);
    auto scores = at::mm(input, gate.t()).sigmoid_();
    auto wanted = reference_routes(scores,bias);
    if (count!=x.size(0)) wanted=gather_routes(group,wanted,x.size(0));
    check_routes(group,"ROUTER3",mode,x.size(0),wanted,actual);
    static thread_local unsigned counts[3][4]{};
    auto& n = counts[mode][x.size(0)==2048 ? 0 : x.size(0)==4096 ? 1 : x.size(0)==8192 ? 2 : 3];
    if (++n % 92 == 0 && !group.rank())
        std::cerr << "ROUTER3 audit mode=" << mode << " tokens=" << x.size(0)
                  << " layers=" << n << " exact=1\n";
}

struct Transfer {
    cudaEvent_t done{};
    Transfer() { check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming)); }
    ~Transfer() { cudaEventDestroy(done); }
    Transfer(const Transfer&) = delete;
};

struct Source {
    std::array<at::Tensor, 3> packed;
    std::array<at::Tensor, 3> scales;
};

// W1 and W3 split along output rows. W2 consumes the same channels, so each
// rank needs a rectangular column slice of every W2 row, including its scales.
template<int Divisor>
void pack(const at::Tensor& src, std::uint8_t* dst, int projection, int tp) {
    constexpr int bytes = matrix / Divisor;
    const auto* ptr = src.const_data_ptr<std::uint8_t>();
    if (projection != 1) {
        std::memcpy(dst, ptr + tp * bytes, bytes);
    } else {
        constexpr int row = inner / Divisor;
        for (int i = 0; i < moe::hidden; ++i)
            std::memcpy(dst + i * row, ptr + (4 * i + tp) * row, row);
    }
}

at::Tensor source(const Weights& w, const std::string& name, int rows, int cols) {
    auto value = w.host(name);
    TORCH_CHECK(value.device().is_cpu() && value.is_contiguous() && value.scalar_type() == at::kByte
                && value.dim() == 2 && value.size(0) == rows && value.size(1) == cols,
                "Bad MXFP4 tensor: ", name);
    return value;
}

// Diagnostic replay only. This copy synchronizes the stream, so keep it
// entirely off the normal path. Emit aggregate counts, never raw routing IDs.
void profile_routes(int layer, const at::Tensor& global_ids,int step) {
    auto host = global_ids.cpu().contiguous();
    const auto* ids = host.const_data_ptr<int64_t>();
    for (int64_t t = 0; t < host.size(0); t += step) {
        const int n = static_cast<int>(std::min<int64_t>(step, host.size(0) - t));
        std::array<int, moe::experts> counts{};
        for (int64_t i = t * moe::topk; i < (t + n) * moe::topk; ++i) ++counts[ids[i]];
        for (int ep = 0; ep < 2; ++ep) {
            int active = 0, peak = 0, routes = 0, tiles8 = 0, tiles32 = 0, tiles64 = 0;
            for (int i = 0; i < local; ++i) {
                const int count = counts[ep * local + i];
                active += count > 0;
                peak = std::max(peak, count);
                routes += count;
                tiles8 += (count + 7) / 8;
                tiles32 += (count + 31) / 32;
                tiles64 += (count + 63) / 64;
            }
            std::ostringstream line;
            line << "moe_profile layer=" << layer << " tokens=" << n << " ep=" << ep
                 << " routes=" << routes << " active=" << active << " peak=" << peak
                 << " tiles8=" << tiles8 << " tiles32=" << tiles32 << " tiles64=" << tiles64 << '\n';
            std::clog << line.str();
        }
    }
}
}  // namespace

Experts::Experts(const Weights& w, int layer) : first_((w.rank() / 4) * local) {
    TORCH_CHECK(w.rank() >= 0 && w.rank() < 8 && layer >= 1 && layer < 93,
                "Kimi routed experts require rank 0..7 and zero-based layer 1..92");
    const auto* profile = std::getenv("CLOUDSLLM_MOE_PROFILE");
    if (w.rank() == 0 && profile && std::strcmp(profile, "1") == 0) profile_layer_ = layer;
    if (auto* mode=std::getenv("CLOUDSLLM_MOE_LAYOUT")) {
        if (std::strcmp(mode,"tiled")==0) layout_=Layout::tiled;
        else if (std::strcmp(mode,"panel")==0) layout_=Layout::panel;
        else if (std::strcmp(mode,"prefill")==0) layout_=Layout::prefill;
#ifdef CLOUDSLLM_USE_FLASHINFER
        else if (std::strcmp(mode,"flashinfer")==0) fi_=fi::Runtime::acquire(w.rank());
#endif
        else TORCH_CHECK(std::strcmp(mode,"original")==0,"Unknown MoE layout");
    }
    const int tp = w.rank() % 4;
    const std::string base = "model.layers." + std::to_string(layer) + ".block_sparse_moe.";
    gate_ = w.get(base + "gate.weight");
    TORCH_CHECK(gate_.scalar_type()==at::kBFloat16);
    gate_ = gate_.to(at::kFloat);
    bias_ = w.get(base + "gate.e_score_correction_bias");
    TORCH_CHECK(gate_.dim() == 2 && gate_.size(0) == moe::experts && gate_.size(1) == width &&
                bias_.dim() == 1 && bias_.size(0) == moe::experts && bias_.scalar_type() == at::kFloat,
                "Unexpected Kimi router dimensions or bias type");
    const auto opts = gate_.options().dtype(at::kByte);
    packed_ = at::empty({local, 3, matrix / 2}, opts);
    scales_ = at::empty({local, 3, matrix / 32}, opts);

    // Batch the 2688 small views into 56 contiguous DMA transfers. The CPU
    // packs the next batch while the device consumes the other pinned buffer.
    const auto pinned = at::TensorOptions().dtype(at::kByte).device(at::kCPU).pinned_memory(true);
    auto p = at::empty({2, chunk, 3, matrix / 2}, pinned);
    auto s = at::empty({2, chunk, 3, matrix / 32}, pinned);
    Transfer transfers[2];
    const auto stream = c10::cuda::getCurrentCUDAStream();
    for (int begin = 0; begin < local; begin += chunk) {
        std::array<Source, chunk> sources;
        for (int i = 0; i < chunk; ++i) {
            const auto expert = base + "experts." + std::to_string(first_ + begin + i);
            for (int j = 0; j < 3; ++j) {
                const auto key = expert + ".w" + std::to_string(j + 1) + ".weight_";
                const int rows = j == 1 ? moe::hidden : moe::intermediate;
                const int cols = j == 1 ? moe::intermediate : moe::hidden;
                sources[i].packed[j] = source(w, key + "packed", rows, cols / 2);
                sources[i].scales[j] = source(w, key + "scale", rows, cols / 32);
            }
        }
        const int slot = (begin / chunk) % 2;
        auto* packed = p[slot].data_ptr<std::uint8_t>();
        auto* scales = s[slot].data_ptr<std::uint8_t>();
        if (begin >= 2 * chunk) check(cudaEventSynchronize(transfers[slot].done));
        at::parallel_for(0, chunk, 4, [&](int64_t lo, int64_t hi) {
            for (auto i = lo; i < hi; ++i) {
                for (int j = 0; j < 3; ++j) {
                    pack<2>(sources[i].packed[j], packed + (3 * i + j) * (matrix / 2), j, tp);
                    pack<32>(sources[i].scales[j], scales + (3 * i + j) * (matrix / 32), j, tp);
                }
            }
        });
#ifdef CLOUDSLLM_USE_FLASHINFER
        if (fi_)
            fi_->upload(begin,p[slot],s[slot],packed_,scales_);
        else
#endif
        {
            packed_.narrow(0, begin, chunk).copy_(p[slot], true);
            scales_.narrow(0, begin, chunk).copy_(s[slot], true);
        }
        check(cudaEventRecord(transfers[slot].done, stream.stream()));
    }
    for (auto& transfer : transfers) check(cudaEventSynchronize(transfer.done));
#ifdef CLOUDSLLM_USE_FLASHINFER
    if (fi_) fi_->preflight(packed_,scales_);
#endif
    if (layout_!=Layout::original) {
        auto weights=at::empty_like(packed_), factors=at::empty_like(scales_);
        check(moe::prepare_tp4(packed_.const_data_ptr<uint8_t>(),scales_.const_data_ptr<uint8_t>(),
                              weights.data_ptr<uint8_t>(),factors.data_ptr<uint8_t>(),local,
                              stream.stream()));
        packed_=std::move(weights);
        scales_=std::move(factors);
    }
}

#ifdef CLOUDSLLM_USE_FLASHINFER
bool Experts::fp32_latent() const { return fi_ && fi_->fp32_latent(); }
namespace {
bool use_front6() {
    auto* impl=std::getenv("CLOUDSLLM_LATENT4_IMPL");
    return enabled6("CLOUDSLLM_LATENT4") && (!impl || !*impl || !std::strcmp(impl,"nvls")) &&
           (GateRows::configured().code()&2) && router3_mode()==2 && enabled6("CLOUDSLLM_GATE4") &&
           // These audits explicitly request the original projection or route path.
           !enabled6("CLOUDSLLM_LATENT4_AUDIT") && !enabled6("CLOUDSLLM_MX3_SHADOW") &&
           !enabled6("CLOUDSLLM_GATE4_AUDIT") && !enabled6("CLOUDSLLM_ROUTER3_AUDIT");
}
} // namespace

at::Tensor Experts::forward6(const Parallel& group,const at::Tensor& x,const at::Tensor& down,
                             const at::Tensor& slot,front6::Lane lane) const {
    using front6::Panel;
    static_assert(Panel::ranks==GateRows::ranks && Panel::hidden==moe::hidden && Panel::topk==moe::topk);
    const int n=int(x.size(0)),rank=group.rank();
    const Panel p{n};
    const auto current=c10::cuda::getCurrentCUDAStream();
    const auto main=current.stream();
    TORCH_CHECK(current.device_index()==rank && gate_.get_device()==rank && x.device()==gate_.device() &&
                x.scalar_type()==at::kBFloat16 && x.sizes()==at::IntArrayRef({n,width}) &&
                down.device()==x.device() && down.scalar_type()==at::kBFloat16 &&
                down.sizes()==at::IntArrayRef({moe::hidden,width}), "Invalid FRONT6 projection");
    TORCH_CHECK(slot.defined() && slot.device()==x.device() && slot.is_contiguous() &&
                slot.scalar_type()==at::kBFloat16 && slot.sizes()==at::IntArrayRef({n,moe::hidden}) &&
                slot.data_ptr()==group.stage3() && group.multicast3() && lane.ready && lane.done &&
                lane.side!=main && p.end()<=p.q()+2*n*width, "Invalid FRONT6 shared slot or lane");
    auto mc=static_cast<uint8_t*>(group.multicast3());
    auto bytes=group.storage3().view(at::kByte);
    auto q=bytes.narrow(0,p.q(),p.scales()-p.q()).view({n,moe::hidden});
    auto scales=bytes.narrow(0,p.scales(),p.ids()-p.scales()).view({n,moe::hidden/32});
    auto ids=bytes.narrow(0,p.ids(),p.weights()-p.ids()).view(at::kLong).view({n,moe::topk});
    auto weights=bytes.narrow(0,p.weights(),p.end()-p.weights()).view(at::kFloat).view({n,moe::topk});
    const bool audit=enabled6("CLOUDSLLM_FRONT6_AUDIT");
    auto input=x.narrow(0,rank*p.rows(),p.rows());
    auto part=at::mm(input,down.t(),at::kFloat);
    auto router=[&] {
        at::NoTF32Guard exact;
        auto scores=at::mm(input,gate_.to(at::kBFloat16).t(),at::kFloat);
        return fused_routes(scores,bias_,main);
    };

    // The last attention/mix may still read this storage on another rank.
    // Only the main stream uses the TP8 rendezvous (slot 24).
    group.fence3();
    if(audit) {
        bytes.narrow(0,p.q(),p.end()-p.q()).fill_(137);
        group.fence3();
    }
    timing::mark(timing::Stage::projection);
    check(cudaEventRecord(lane.ready,main));
    check(cudaStreamWaitEvent(lane.side,lane.ready,0));
    try {
        check(front6::publish_mx(part.const_data_ptr<float>(),mc,p,rank,lane.side));
        check(cudaEventRecord(lane.done,lane.side));
        auto local_routes=router();
        check(front6::publish_routes(local_routes.ids.const_data_ptr<int64_t>(),
            local_routes.weights.const_data_ptr<float>(),mc,p,rank,main));
        check(cudaStreamWaitEvent(main,lane.done,0));
    } catch (...) {
        // Keep part alive through the side stream even on a host failure.
        (void)cudaStreamSynchronize(lane.side);
        throw;
    }
    group.fence3();  // Both panels are now local. No remote reads during FI.
    if(timing::active) timing::sample_routes(ids.clone(),p.rows()); // SHARED5 overwrites ids.
    timing::mark(timing::Stage::router);

    at::Tensor expected;
    if(audit) {
        // Legacy NVLS projects into the routed prefix and copies out; neither
        // it nor FI's direct BF16 destination overlaps the borrowed panel.
        auto [ref_q,ref_s]=fi_->project4(group,x,down,slot);
        auto ref=gather_routes(group,router(),n);
        auto errors=at::stack({q.ne(ref_q).sum(),scales.ne(ref_s).sum(),ids.ne(ref.ids).sum(),
            weights.view(at::kInt).ne(ref.weights.view(at::kInt)).sum(),
            at::isfinite(weights).logical_not().sum(),at::isfinite(part).logical_not().sum()});
        auto all=group.gather(errors).sum(0,false).cpu().contiguous();
        const auto* e=all.const_data_ptr<int64_t>();
        TORCH_CHECK(!e[0] && !e[1] && !e[2] && !e[3] && !e[4] && !e[5],
                    "FRONT6 input mismatch T=",n," q=",e[0]," scales=",e[1]," ids=",e[2],
                    " weights=",e[3]," nonfinite_weights=",e[4]," nonfinite_projection=",e[5]);
        expected=fi_->run(packed_,scales_,ref_q,ref.ids,ref.weights,true,slot,ref_s).clone();
        slot.fill_(NAN);
    }
    if(profile_layer_) profile_routes(profile_layer_,ids,fi_->capacity(true));
    auto result=fi_->run(packed_,scales_,q,ids,weights,true,slot,scales);
    if(audit) {
        auto errors=at::stack({result.view(at::kByte).ne(expected.view(at::kByte)).sum(),
                               at::isfinite(result).logical_not().sum()});
        auto all=group.gather(errors).sum(0,false).cpu().contiguous();
        const auto* e=all.const_data_ptr<int64_t>();
        TORCH_CHECK(!e[0] && !e[1],"FRONT6 FI BF16 mismatch T=",n," bytes=",e[0]," nonfinite=",e[1]);
    }
    if(!rank) {
        static thread_local unsigned calls[2][2]{};
        auto& count=calls[audit][n==16384];
        if(++count==1 || (audit && !(count%92)))
            std::cerr<<"[front6] T="<<n<<" blocks="<<Panel::blocks<<" layers="<<count
                     <<(audit ? " audit=1 mx_exact=1 routes_exact=1 fi_exact=1" : " audit=0")<<"\n";
    }
    // All inputs are consumed locally on main before SHARED5 can write its
    // own rows. The existing SHARED5 fence protects the later remote reads.
    return result;
}

at::Tensor Experts::forward_fp32(const Parallel& group, const at::Tensor& normed,
                                 const at::Tensor& projection, bool wide4,
                                 const at::Tensor& routed_slot,front6::Lane lane, bool verify5) const {
    TORCH_CHECK(fp32_latent(),"FP32 latent requires FI front mode");
    if (wide4) {
        if(lane.side && front6::Panel{int(normed.size(0))}.supported(fi_->capacity(true)) && use_front6())
            return forward6(group,normed,projection,routed_slot,lane);
        auto [latent,scales]=fi_->project4(group,normed,projection,routed_slot);
        return forward(group,normed,latent,true,routed_slot,scales);
    }
    return forward(group,normed,at::mm(normed,projection.t(),at::kFloat),false,routed_slot,{},verify5);
}
#endif

at::Tensor Experts::forward(const Parallel& group, const at::Tensor& normed, const at::Tensor& latent,
                            bool wide4, const at::Tensor& routed_slot, const at::Tensor& mx_scales,
                            bool verify5) const {
    auto dtype = at::kBFloat16;
    int step = layout_==Layout::prefill ? moe::PrefillRoutingPlan::capacity : tile;
#ifdef CLOUDSLLM_USE_FLASHINFER
    if (fp32_latent()) dtype = at::kFloat;
    if (fi_) step = fi_->capacity(wide4);
#endif
    TORCH_CHECK(normed.dim() == 2 && latent.dim() == 2 && normed.size(0) > 0 &&
                normed.size(0) == latent.size(0) && normed.size(1) == width &&
                latent.size(1) == moe::hidden && normed.scalar_type() == at::kBFloat16 &&
                (!mx_scales.defined() || (wide4 && dtype==at::kFloat)) &&
                latent.scalar_type() == (mx_scales.defined()?at::kByte:dtype) &&
                normed.device() == gate_.device() && latent.device() == gate_.device(),
                "Invalid Kimi router or latent input shape, device or precision");
    const auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(stream.device_index() == gate_.get_device(), "Wrong device for routed experts");
    const auto tokens = normed.size(0);
    TORCH_CHECK(!wide4 || tokens==8192 || tokens==16384, "Unexpected WIDE4 row count");
    const auto capacity = std::min<int64_t>(step, tokens);
    timing::mark(timing::Stage::projection);
    at::NoTF32Guard exact_router;
    const auto gate = GateRows::configured();
    auto [start, count] = gate.slice(tokens, group.rank());
    // Extend only the configured large-prefill sharding policy.
    if (wide4 && (gate.code() & 2)) {
        count = tokens / GateRows::parts;
        start = (group.rank() % GateRows::parts) * count;
    }
    const int mode = count != tokens ? router3_mode() : 0;
    // ROUTER7 changes only the post-projection operation on replicated rows.
    const bool small = verify5 && count == tokens && router7_rows(tokens) && enabled6("CLOUDSLLM_ROUTER7");
    if (mode == 2 && (tokens == 4096 || wide4)) {
        count = tokens / GateRows::ranks;
        start = group.rank() * count;
    }
    auto input = count == tokens ? normed : normed.narrow(0, start, count);
    const bool tc=(wide4 && mode==2 && enabled6("CLOUDSLLM_GATE4")) ||
                  (small && enabled6("CLOUDSLLM_ROUTER_TC7"));
    // Both operands originated as BF16. The FP32 output goes straight to
    // sigmoid + biased selection. No BF16 rounding of the routing logits.
    auto scores = tc ? at::mm(input, gate_.to(at::kBFloat16).t(), at::kFloat)
                     : at::mm(input.to(at::kFloat), gate_.t());
    if (!mode && !small) scores.sigmoid_();
    timing::mark(timing::Stage::router);
    Routes routes=(mode || small) ? fused_routes(scores,bias_,stream.stream()) : reference_routes(scores,bias_);
    if(tc && enabled6(small ? "CLOUDSLLM_ROUTER7_AUDIT" : "CLOUDSLLM_GATE4_AUDIT"))
        audit_projection(group,input,gate_,bias_,routes);
    if (count != tokens) routes = gather_routes(group, routes, tokens);
    if (mode) {
        static thread_local unsigned seen = 0;
        const unsigned shape = tokens==2048 ? 0 : tokens==4096 ? 1 : tokens==8192 ? 2 : 3;
        const unsigned bit = 1u << (4*mode + shape);
        if (!(seen & bit) && !group.rank()) {
            seen |= bit;
            std::cerr << "ROUTER3 hit mode=" << mode << " tokens=" << tokens
                      << " local=" << count << "\n";
        }
        const auto* audit = std::getenv("CLOUDSLLM_ROUTER3_AUDIT");
        if (audit && !std::strcmp(audit,"1"))
            audit_router3(group, mode, normed, gate_, bias_, routes);
    } else if (small) {
        const bool audit = enabled6("CLOUDSLLM_ROUTER7_AUDIT");
        if (audit)
            check_routes(group,"ROUTER7",1,tokens,reference_routes(scores.sigmoid(),bias_),routes);
        if (!group.rank()) {
            static thread_local unsigned calls[2][49]{};
            auto& n = calls[audit][tokens/5];
            if (++n == 1 || (audit && n % 92 == 0))
                std::cerr << "ROUTER7 hit tokens=" << tokens << " layers=" << n
                          << (tc ? " tensor_core=1" : "") << (audit ? " audit=1 exact=1" : " audit=0") << "\n";
        }
    }
    auto& [ids,mixing] = routes;
    if (timing::active) timing::sample_routes(ids,count==tokens?0:int(count));
    if (profile_layer_) profile_routes(profile_layer_, ids,step);
#ifdef CLOUDSLLM_USE_FLASHINFER
    if (fi_) {
        // The FI launcher applies the EP offset. Feed all normalized global routes.
        timing::mark(timing::Stage::router);
        return fi_->run(packed_,scales_,latent,ids,mixing,wide4,routed_slot,mx_scales);
    }
#endif
    ids = at::where((ids >= first_) & (ids < first_ + local), ids - first_, -1).to(at::kInt);
    timing::mark(timing::Stage::router);

    auto x = latent.contiguous();
    size_t bytes=layout_==Layout::prefill ? sizeof(moe::PrefillRoutingPlan) : sizeof(moe::WideRoutingPlan);
    static_assert(sizeof(moe::PrefillRoutingPlan)>=sizeof(moe::WideRoutingPlan));
    auto plan = at::empty({static_cast<int64_t>(bytes)}, packed_.options());
    auto activated = at::empty({capacity, moe::topk, inner}, x.options());
    auto projected = at::empty({capacity, moe::topk, moe::hidden}, bias_.options());
    auto out = at::empty({tokens, moe::hidden}, bias_.options());
    for (int64_t t = 0; t < tokens; t += step) {
        const int n = static_cast<int>(std::min<int64_t>(step, tokens - t));
        moe::Arguments args{
            packed_.const_data_ptr<std::uint8_t>(), scales_.const_data_ptr<std::uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr<at::BFloat16>()) + t * moe::hidden,
            ids.const_data_ptr<int>() + t * moe::topk, mixing.const_data_ptr<float>() + t * moe::topk,
            nullptr, reinterpret_cast<__nv_bfloat16*>(activated.data_ptr<at::BFloat16>()),
            projected.data_ptr<float>(), out.data_ptr<float>() + t * moe::hidden,
        };
        if (layout_==Layout::prefill && n>=512) {
            check(moe::run_prefill_tp4(args,n,static_cast<moe::PrefillRoutingPlan*>(plan.data_ptr()),
                                       stream.stream()));
        } else {
            auto run=layout_==Layout::original ? moe::run_wide_tp4 :
                     layout_==Layout::panel && n>=512 ? moe::run_panel_tp4 : moe::run_tiled_tp4;
            check(run(args,n,static_cast<moe::WideRoutingPlan*>(plan.data_ptr()),stream.stream()));
        }
    }
    return out;
}

}  // namespace cloudsllm
