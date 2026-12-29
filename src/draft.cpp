#include "cloudsllm/draft.hpp"
#include "cloudsllm/nucleus.hpp"
#include "cloudsllm/checkpoint.hpp"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "cloudsllm/weights.hpp"

#include <ATen/ATen.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace cloudsllm {
namespace {
using at::Tensor;
constexpr int hidden = 7168, heads = 96, vocab = 163840;
constexpr int window = 1024, context = 1 << 20, mask_id = 163824;
constexpr int width = 5, proposals = width - 1, candidates = 32;
constexpr int latent = 512, rotary = 64, kv_dim = latent + rotary;

void check_ids(const Tensor& t, at::IntArrayRef shape, at::Device device) {
    TORCH_CHECK(t.sizes() == shape && t.device() == device &&
                (t.scalar_type() == at::kLong || t.scalar_type() == at::kInt),
                "Expected integer indices ", shape, " on ", device);
}

void check_uniforms(const Tensor& u, at::IntArrayRef shape, at::Device device) {
    TORCH_CHECK(u.sizes() == shape && u.device() == device && u.scalar_type() == at::kFloat,
                "Expected FP32 uniforms ", shape, " on ", device);
    at::_assert_async(((u >= 0) & (u < 1)).all(), "Expected uniforms in [0,1)");
}

// Keep the FP32 scan schedule used for a batch of two identical rows.
// A single long CUDA scan may reassociate floating-point partial sums. A
// second row is purely a scan work item, never an extra token, candidate,
// request, or random draw. Leave all other sizes and the legacy mode alone.
Tensor vocabulary_cdf(const Tensor& weights) {
    const bool stable=[] {
        const auto* s=std::getenv("CLOUDSLLM_STABLE_CDF");
        TORCH_CHECK(!s || !std::strcmp(s,"0") || !std::strcmp(s,"1"),
                    "CLOUDSLLM_STABLE_CDF must be 0 or 1");
        return s && !std::strcmp(s,"1");
    }();
    if (!stable || !weights.is_cuda() || weights.scalar_type()!=at::kFloat ||
        weights.dim()!=2 || weights.size(0)!=1 || weights.size(1)!=vocab)
        return weights.cumsum(-1);
    static thread_local bool announced=false;
    if (!announced) {
        std::fprintf(stderr,"stable_cdf rank=%d shape=1x%d scan_rows=2 fp32=1\n",
                     int(weights.get_device()),vocab);
        announced=true;
    }
    auto two=at::cat({weights,weights},0);
    return two.cumsum(-1).narrow(0,0,1);
}

// Inverse CDF over nonnegative, not necessarily normalized weights. A final
// clamp below 1 avoids sampling a zero-mass tail after FP32 roundoff.
Tensor draw(const Tensor& weights, const Tensor& uniform) {
    auto cdf = vocabulary_cdf(weights);
    auto mass = cdf.select(-1, weights.size(-1) - 1);
    at::_assert_async(((mass > 0) & at::isfinite(mass)).all(), "Empty sampling distribution");
    auto coin = at::minimum(uniform * mass, at::nextafter(mass, at::zeros_like(mass)));
    return (cdf <= coin.unsqueeze(-1)).sum(-1);
}

Tensor rms(const Tensor& x, const Tensor& weight) {
    auto f = x.to(at::kFloat);
    return (f * at::rsqrt(f.square().mean(-1, true) + 1e-5) * weight).to(x.scalar_type());
}

Tensor frequencies(at::Device device) {
    auto boundary = [](double turns) {
        return rotary * std::log(32768. / (turns * 2 * std::numbers::pi)) /
               (2 * std::log(50000.));
    };
    const double lo = std::floor(boundary(32)), hi = std::ceil(boundary(1));
    auto i = at::arange(rotary / 2, at::TensorOptions().device(device).dtype(at::kFloat));
    auto ramp = ((i - lo) / (hi - lo)).clamp(0, 1);
    auto base = at::pow(50000., i * (2. / rotary));
    return (1. - ramp) / base + ramp / (32. * base);
}

struct Rotation {
    Tensor cos, sin;
    explicit Rotation(const Tensor& phase) : cos(phase.cos()), sin(phase.sin()) {}
    Tensor apply(const Tensor& x) const {
        auto z = x.to(at::kFloat).unflatten(-1, {rotary / 2, 2});
        auto even = z.select(-1, 0), odd = z.select(-1, 1);
        auto c = x.dim() == 4 ? cos.unsqueeze(2) : cos;
        auto s = x.dim() == 4 ? sin.unsqueeze(2) : sin;
        return at::stack({even * c - odd * s, even * s + odd * c}, -1)
            .flatten(-2).to(x.scalar_type());
    }
};

struct Conv {
    Tensor base, projection;
    // Both the input and output filter depend on this branch's normalized input.
    Tensor coefficients(const Tensor& x) const {
        auto groups = at::linear(x, projection).unflatten(-1, {2, 2, hidden / 16});
        return at::repeat_interleave(groups.to(at::kFloat), 16, -1) + base.to(at::kFloat);
    }
    static Tensor apply(const Tensor& x, const Tensor& coeff, int side) {
        auto taps = coeff.select(-3, side);
        auto previous = at::constant_pad_nd(x.narrow(1, 0, width - 1), {0, 0, 1, 0});
        return (x * taps.select(-2, 0) + previous * taps.select(-2, 1)).to(x.scalar_type());
    }
};

struct Layer {
    Tensor input_norm, post_norm, qa, qa_norm, qb, kva, kva_norm, kvb, out, up, gate, down;
    Conv attention_filter, mlp_filter;

    // Store both the normed latent and interleaved YaRN key in E4M3.
    Tensor kv(const Tensor& x, const Rotation& rotation) const {
        auto z = at::linear(x, kva);
        auto content = rms(z.narrow(-1, 0, latent), kva_norm);
        auto position = rotation.apply(z.narrow(-1, latent, rotary));
        return at::cat({content, position}, -1).clamp(-448, 448)
            .to(at::kFloat8_e4m3fn).view(at::kByte);
    }

    Tensor forward(Tensor x, const Tensor& cache, const Tensor& visible,
                   const Rotation& rotation) const {
        auto z = rms(x, input_norm);
        auto coeff = attention_filter.coefficients(z);
        z = Conv::apply(z, coeff, 0);
        auto q = at::linear(rms(at::linear(z, qa), qa_norm), qb).unflatten(-1, {heads, 192});
        auto weights = kvb.view({heads, 256, latent});
        auto content = at::einsum("bthd,hdk->bthk",
                                   {q.narrow(-1, 0, 128), weights.narrow(1, 0, 128)});
        auto position = rotation.apply(q.narrow(-1, 128, rotary));
        auto query = at::cat({content, position}, -1).to(at::kFloat);
        // The incoming mask positions participate only within this block.
        auto history = at::cat({cache, kv(z, rotation)}, 1).view(at::kFloat8_e4m3fn).to(at::kFloat);
        static const double scale = std::pow(1. + 0.1 * std::log(32.), 2) / std::sqrt(192.);
        auto scores = at::einsum("bthk,bsk->bths", {query, history}) * scale;
        auto probs = scores.masked_fill(~visible.unsqueeze(2), -INFINITY).softmax(-1);
        auto value = at::einsum("bths,bsk->bthk", {probs, history.narrow(-1, 0, latent)});
        auto projected = at::einsum("bthk,hdk->bthd", {value.to(at::kBFloat16),
                                                         weights.narrow(1, 128, 128)});
        x = x + Conv::apply(at::linear(projected.flatten(-2), out), coeff, 1);
        z = rms(x, post_norm);
        coeff = mlp_filter.coefficients(z);
        z = Conv::apply(z, coeff, 0);
        auto mid = at::silu(at::linear(z, gate)) * at::linear(z, up);
        return x + Conv::apply(at::linear(mid, down), coeff, 1);
    }
};
}  // namespace

struct Draft::Impl {
    int batch;
    Tensor embed, head, fc, hidden_norm, norm, projection, predecessor, successor;
    Tensor freq, storage, lengths, slots;
    std::array<Layer, 5> layers;
};

Draft::~Draft() = default;

Draft::Draft(const Weights& w, const Tensor& embed, const Tensor& head, int batch)
    : impl_(std::make_unique<Impl>()) {
    TORCH_CHECK(batch > 0 && embed.sizes() == at::IntArrayRef({vocab, hidden}) &&
                head.sizes() == embed.sizes() && embed.device() == head.device() &&
                embed.scalar_type() == at::kBFloat16 && head.scalar_type() == at::kBFloat16,
                "Invalid draft batch or target embedding/head");
    auto& m = *impl_;
    m.batch = batch;
    m.embed = embed;
    m.head = head;
    auto get = [&](const std::string& name, at::IntArrayRef shape) {
        auto t = w.get(name);
        TORCH_CHECK(t.sizes() == shape && t.scalar_type() == at::kBFloat16 &&
                    t.device() == embed.device(), "Invalid draft tensor ", name);
        return t;
    };
    m.fc = get("fc.weight", {hidden, 6 * hidden});
    m.hidden_norm = get("hidden_norm.weight", {hidden});
    m.norm = get("norm.weight", {hidden});
    m.projection = get("candidate_selector.hidden_projection.weight", {256, hidden});
    m.predecessor = get("candidate_selector.predecessor_codebook", {vocab, 256});
    m.successor = get("candidate_selector.successor_codebook", {vocab, 256});
    for (int i = 0; i < 5; ++i) {
        auto& layer = m.layers[i];
        auto prefix = "layers." + std::to_string(i) + ".";
        auto attn = prefix + "self_attn.";
        layer.input_norm = get(prefix + "input_layernorm.weight", {hidden});
        layer.post_norm = get(prefix + "post_attention_layernorm.weight", {hidden});
        layer.qa = get(attn + "q_a_proj.weight", {1536, hidden});
        layer.qa_norm = get(attn + "q_a_layernorm.weight", {1536});
        layer.qb = get(attn + "q_b_proj.weight", {heads * 192, 1536});
        layer.kva = get(attn + "kv_a_proj_with_mqa.weight", {kv_dim, hidden});
        layer.kva_norm = get(attn + "kv_a_layernorm.weight", {latent});
        layer.kvb = get(attn + "kv_b_proj.weight", {heads * 256, latent});
        layer.out = get(attn + "o_proj.weight", {hidden, heads * 128});
        layer.up = get(prefix + "mlp.up_proj.weight", {14336, hidden});
        layer.gate = get(prefix + "mlp.gate_proj.weight", {14336, hidden});
        layer.down = get(prefix + "mlp.down_proj.weight", {hidden, 14336});
        auto filter = [&](const std::string& branch) {
            return Conv{get(prefix + branch + ".base_kernel", {2, 2, hidden}),
                        get(prefix + branch + ".kernel_projection.weight", {hidden / 4, hidden})};
        };
        layer.attention_filter = filter("attention_conv");
        layer.mlp_filter = filter("mlp_conv");
    }
    m.freq = frequencies(embed.device());
    m.storage = at::zeros({5, batch, window, kv_dim}, embed.options().dtype(at::kByte));
    m.lengths = at::zeros({batch}, embed.options().dtype(at::kLong));
    m.slots = at::arange(batch, m.lengths.options());
}

void Draft::reset() { impl_->lengths.zero_(); }

void Draft::select(Tensor slots) {
    auto& m = *impl_;
    TORCH_CHECK(slots.dim() == 1 && slots.size(0) > 0 && slots.size(0) <= m.lengths.numel());
    check_ids(slots, {slots.size(0)}, m.embed.device());
    auto sorted = std::get<0>(slots.sort());
    auto legal = ((slots >= 0) & (slots < m.lengths.numel())).all();
    if (slots.numel() > 1)
        legal = legal & (sorted.slice(0,1) > sorted.narrow(0,0,slots.numel()-1)).all();
    at::_assert_async(legal, "Invalid draft slots");
    m.slots = slots.to(at::kLong);
    m.batch = slots.numel();
}

void Draft::clear(int slot) {
    auto& m = *impl_;
    TORCH_CHECK(slot >= 0 && slot < m.lengths.numel());
    m.lengths[slot].zero_();
}

void Draft::checkpoint(int slot,unsigned char* host,bool load) {
    auto& m=*impl_;
    TORCH_CHECK(slot>=0 && slot<m.lengths.numel() && m.storage.is_contiguous());
    constexpr size_t pitch=window*kv_dim;
    static_assert(Checkpoints::draft_bytes==pitch*5+sizeof(int64_t));
    auto stride=m.lengths.numel()*pitch;
    auto stream=c10::cuda::getCurrentCUDAStream().stream();
    auto direction=load?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost;
    auto* gpu=m.storage.data_ptr<uint8_t>()+slot*pitch;
    C10_CUDA_CHECK(cudaMemcpy2DAsync(load?gpu:host,load?stride:pitch,
                                   load?host:gpu,load?pitch:stride,pitch,5,direction,stream));
    void* len=m.lengths.data_ptr<int64_t>()+slot;
    void* cpu=host+5*pitch;
    C10_CUDA_CHECK(cudaMemcpyAsync(load?len:cpu,load?cpu:len,sizeof(int64_t),direction,stream));
}

void Draft::copy_state(int source, int target) {
    auto& m = *impl_;
    TORCH_CHECK(source >= 0 && source < m.lengths.numel() &&
                target >= 0 && target < m.lengths.numel());
    m.lengths[target].copy_(m.lengths[source]);
    m.storage.select(1,target).copy_(m.storage.select(1,source));
}

void Draft::append(const Tensor& features, const Tensor& counts) {
    auto& m = *impl_;
    auto lengths = m.lengths.index_select(0,m.slots);
    const auto steps = features.size(1);
    TORCH_CHECK(features.sizes() == at::IntArrayRef({m.batch, steps, 6, hidden}) &&
                features.scalar_type() == at::kBFloat16 && features.device() == m.embed.device(),
                "Expected BF16 AttnRes features [B,T,6,7168]");
    check_ids(counts, {m.batch}, m.embed.device());
    at::_assert_async(((counts >= 0) & (counts <= steps) & (lengths + counts <= context)).all(),
                      "Invalid target feature count");
    if (!steps) return;
    const auto n = std::min<int64_t>(steps, window);
    auto offsets = (counts.to(at::kLong) - n).clamp_min(0).unsqueeze(1)
                   + at::arange(n, lengths.options());
    auto data = steps > window
        ? features.gather(1, offsets.view({m.batch, n, 1, 1}).expand({-1, -1, 6, hidden}))
        : features;
    auto positions = lengths.unsqueeze(1) + offsets;
    auto slots = (positions.remainder(window) + m.slots.unsqueeze(1)*window).flatten();
    auto valid = (offsets < counts.unsqueeze(1)).unsqueeze(-1);
    Rotation rotation(positions.to(at::kFloat).unsqueeze(-1) * m.freq);
    auto z = rms(at::linear(data.flatten(2), m.fc), m.hidden_norm);
    for (int i = 0; i < 5; ++i) {
        auto layer_cache = m.storage[i].view({-1,kv_dim});
        auto rows = m.layers[i].kv(z, rotation);
        auto old = layer_cache.index_select(0,slots).view_as(rows);
        layer_cache.index_copy_(0,slots,at::where(valid,rows,old).view({-1,kv_dim}));
    }
    m.lengths.index_copy_(0,m.slots,lengths+counts);
}

DraftProposal Draft::propose(const Tensor& anchor, const Tensor& uniforms) const {
    const auto& m = *impl_;
    auto lengths = m.lengths.index_select(0,m.slots);
    check_ids(anchor, {m.batch}, m.embed.device());
    check_uniforms(uniforms, {m.batch, proposals}, m.embed.device());
    at::_assert_async(((anchor >= 0) & (anchor < vocab) & (lengths + width <= context)).all(),
                      "Invalid anchor or context");
    auto masks = at::full({m.batch, proposals}, mask_id, anchor.options());
    auto x = at::embedding(m.embed, at::cat({anchor.unsqueeze(1), masks}, 1));
    auto positions = lengths.unsqueeze(1) + at::arange(width, lengths.options());
    Rotation rotation(positions.to(at::kFloat).unsqueeze(-1) * m.freq);
    auto last = lengths.unsqueeze(1) - 1;
    auto old = last - (last - at::arange(window, lengths.options())).remainder(window);
    auto keys = at::cat({old, positions}, 1).unsqueeze(1);
    auto distance = positions.unsqueeze(-1) - keys;
    auto visible = (keys >= 0) & (distance >= 0) & (distance < window);
    for (int i = 0; i < 5; ++i) x = m.layers[i].forward(
        x, m.storage[i].index_select(0,m.slots), visible, rotation);
    auto z = rms(x.narrow(1, 1, proposals), m.norm);
    auto [unary, ids] = at::linear(z, m.head).topk(candidates, -1);
    auto projected = at::linear(z, m.projection);
    auto previous = anchor;
    std::vector<Tensor> tokens, rows;
    for (int t = 0; t < proposals; ++t) {
        auto choices = ids.select(1, t);
        auto successors = at::embedding(m.successor, choices);
        auto query = at::embedding(m.predecessor, previous) * projected.select(1, t);
        auto offset = at::bmm(successors, query.unsqueeze(-1)).squeeze(-1);
        auto scores = unary.select(1, t).to(at::kFloat) + offset.to(at::kFloat);
        auto q = scores.softmax(-1);
        auto ix = draw(q, uniforms.select(1, t));
        previous = choices.gather(1, ix.unsqueeze(-1)).squeeze(-1);
        tokens.push_back(previous);
        rows.push_back(q);
    }
    return {at::stack(tokens, 1), ids, at::stack(rows, 1)};
}

namespace {
// The reference backend uses a probability threshold, so all tokens tied at
// the boundary stay in the nucleus. Sorting is the eager correctness path.
Tensor target_distribution(const Tensor& logits) {
    TORCH_CHECK(logits.is_floating_point() && logits.size(-1) > 0, "Invalid target logits");
    static const bool radix=std::getenv("CLOUDSLLM_RADIX_TOPP") &&
                            std::strcmp(std::getenv("CLOUDSLLM_RADIX_TOPP"),"1")==0;
    if (radix && logits.is_cuda()) return nucleus::distribution(logits);
    auto probs = logits.to(at::kFloat).softmax(-1);
    auto sorted = std::get<0>(probs.sort(-1, true));
    auto index = (vocabulary_cdf(sorted) < 0.95).sum(-1, true).clamp_max_(logits.size(-1) - 1);
    auto cutoff = sorted.gather(-1, index);
    probs.masked_fill_(probs < cutoff, 0);
    return probs.div_(probs.sum(-1, true));
}
}  // namespace

Tensor sample_target(const Tensor& logits, const Tensor& uniforms) {
    TORCH_CHECK(logits.dim() == 2 && logits.size(0) > 0, "Expected target logits [B,V]");
    check_uniforms(uniforms, {logits.size(0)}, logits.device());
    return draw(target_distribution(logits), uniforms);
}

// Sun et al., Block Verification Accelerates Speculative Decoding, Algorithm 2.
// https://arxiv.org/abs/2403.10444 . This is *not* token-wise rejection:
// a lower likelihood ratio at one position may recover at the next.
BlockResult verify_block(const Tensor& logits, const Tensor& tokens, const Tensor& candidate_ids,
                         const Tensor& q, const Tensor& uniforms) {
    const auto batch = logits.size(0);
    TORCH_CHECK(logits.dim() == 3 && batch > 0 && logits.size(1) == width,
                "Expected target logits [B,5,V]");
    TORCH_CHECK(q.dim() == 3 && q.size(0) == batch && q.size(1) == proposals && q.size(2) > 0 &&
                q.size(2) <= logits.size(2) && q.device() == logits.device() &&
                q.scalar_type() == at::kFloat, "Expected FP32 selector probabilities [B,4,K]");
    check_ids(tokens, {batch, proposals}, logits.device());
    check_ids(candidate_ids, q.sizes(), logits.device());
    check_uniforms(uniforms, {batch, width}, logits.device());
    const auto ids = candidate_ids.to(at::kLong);
    const auto chosen = tokens.to(at::kLong).unsqueeze(-1);
    auto sorted = std::get<0>(ids.sort(-1));
    auto n = ids.size(-1);
    at::_assert_async(((sorted.narrow(-1, 1, n - 1) > sorted.narrow(-1, 0, n - 1)).all() &
                       (sorted >= 0).all() & (sorted < logits.size(2)).all()),
                      "Invalid or repeated draft candidate IDs");
    auto sampled_q = (q * (ids == chosen)).sum(-1);
    at::_assert_async(((q >= 0).all() & (q <= 1).all() & (sampled_q > 0).all() &
                       ((q.sum(-1) - 1).abs() < 1e-5).all()), "Invalid draft path or probabilities");

    auto p = target_distribution(logits);
    auto target = p.narrow(1, 0, proposals);
    auto sampled_p = target.gather(-1, chosen).squeeze(-1);
    // r[i] is the likelihood-ratio bound for the first i proposed tokens.
    std::vector<Tensor> ratios{at::ones({batch}, p.options())};
    for (int i = 0; i < proposals; ++i) {
        ratios.push_back((ratios.back() * sampled_p.select(1, i) /
                          sampled_q.select(1, i)).clamp_max(1));
    }
    const auto r = at::stack(ratios, 1);
    // Reuse the target buffer as unnormalized corrections. q is sparse and
    // every row has unique IDs. Leave row 4 intact for the all-accepted case.
    target.mul_(r.narrow(1, 0, proposals).unsqueeze(-1));
    target.scatter_(-1, ids, (target.gather(-1, ids) - q).clamp_min(0));
    auto mass = target.narrow(1, 1, proposals - 1).sum(-1);
    auto inner = r.narrow(1, 1, proposals - 1);
    auto h = at::where(inner == 1, inner, mass / (mass + (1 - inner)));
    auto threshold = at::cat({h, r.narrow(1, proposals, 1)}, 1);
    auto pass = uniforms.narrow(1, 0, proposals) < threshold;
    auto lengths = at::arange(1, width, ids.options());
    auto accepted = (pass * lengths).amax(1);
    auto row = accepted.view({batch, 1, 1}).expand({-1, 1, logits.size(2)});
    auto correction = p.gather(1, row).squeeze(1);
    auto bonus = draw(correction, uniforms.select(1, proposals));
    return {(accepted + 1).to(at::kInt), bonus};
}

}  // namespace cloudsllm
