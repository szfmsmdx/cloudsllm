#include "cloudsllm/experts.hpp"
#include "cloudsllm/gate_rows.hpp"
#include "cloudsllm/decode_gate.hpp"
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
#endif

at::Tensor Experts::forward(const Parallel& group, const at::Tensor& normed,
                            const at::Tensor& latent, bool verify_five) const {
    auto dtype = at::kBFloat16;
    int step = layout_==Layout::prefill ? moe::PrefillRoutingPlan::capacity : tile;
#ifdef CLOUDSLLM_USE_FLASHINFER
    if (fp32_latent()) dtype = at::kFloat;
    if (fi_) step = fi_->capacity();
#endif
    TORCH_CHECK(normed.dim() == 2 && latent.dim() == 2 && normed.size(0) > 0 &&
                normed.size(0) == latent.size(0) && normed.size(1) == width &&
                latent.size(1) == moe::hidden && normed.scalar_type() == at::kBFloat16 &&
                latent.scalar_type() == dtype &&
                normed.device() == gate_.device() && latent.device() == gate_.device(),
                "Invalid Kimi router or latent input shape, device or precision");
    const auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(stream.device_index() == gate_.get_device(), "Wrong device for routed experts");
    const auto tokens = normed.size(0);
    const auto capacity = std::min<int64_t>(step, tokens);
    timing::mark(timing::Stage::projection);
    at::NoTF32Guard exact_router;
    auto [start, count] = GateRows::configured().slice(tokens, group.rank());
    const auto shard = DecodeGate::configured().plan(tokens,verify_five);
    if (shard.parts && !shard.columns) {
        count = shard.block;
        start = group.rank()%shard.parts * count;
    }
    auto rows = [&]() {
        if (count == tokens) return normed;
        // Equal-size NCCL slices for ragged batches. The first tokens rows
        // are live. Copies from the prefix are discarded before expert dispatch.
        int valid = std::clamp(int(tokens)-start,0,count);
        if (!valid) return normed.narrow(0,0,count);
        auto local_rows = normed.narrow(0,start,valid);
        return valid == count ? local_rows :
            at::cat({local_rows,normed.narrow(0,0,count-valid)},0);
    };
    auto input = rows();
    auto weight = shard.columns ?
        gate_.narrow(0,group.rank()%shard.parts*shard.block,shard.block) : gate_;
    auto scores = at::mm(input.to(at::kFloat),weight.t()).sigmoid_();
    if (shard.columns) {
        // Gather the complete global expert order before top-k, including
        // the original tie policy. Never rank local columns independently.
        auto slabs = group.gather(scores).narrow(0,0,shard.parts);
        scores = slabs.transpose(0,1).contiguous().view({tokens,moe::experts});
    }
    timing::mark(timing::Stage::router);
    // Bias affects the top-k selection only. Normalize over all 16 global IDs
    // before suppressing experts that belong to the other EP group.
    auto ids = std::get<1>((scores + bias_).topk(moe::topk, -1, true, true));
    auto mixing = scores.gather(1, ids);
    mixing.div_(mixing.sum(1, true));
    if (count != tokens) {
        // Expert IDs 0..895 are exact in FP32. One collective transports
        // both ID and weight rows. Only the first replica is needed.
        auto routes = at::cat({ids.to(at::kFloat), mixing}, 1);
        auto all = group.gather(routes).view({-1, 2*moe::topk}).narrow(0, 0, tokens);
        ids = all.narrow(1, 0, moe::topk).to(at::kLong).contiguous();
        mixing = all.narrow(1, moe::topk, moe::topk).contiguous();
    }
    if (timing::active)
        timing::sample_routes(ids,count==tokens?0:count,shard.columns?shard.block:0);
    if (profile_layer_) profile_routes(profile_layer_, ids,step);
#ifdef CLOUDSLLM_USE_FLASHINFER
    if (fi_) {
        // The FI launcher applies the EP offset. Feed all normalized global routes.
        timing::mark(timing::Stage::router);
        return fi_->run(packed_,scales_,latent,ids,mixing);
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
