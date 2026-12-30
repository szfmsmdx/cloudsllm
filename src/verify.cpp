#include "cloudsllm/verify.hpp"
#include "cloudsllm/matched.hpp"
#include "cloudsllm/network.hpp"
#include "cloudsllm/distributed_draft.hpp"
#include <ATen/ATen.h>
#include "cloudsllm/timing.hpp"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <iostream>
#include <map>
#include <optional>

namespace cloudsllm {
using at::Tensor;
namespace {
struct Shape {
    int batch, span;
    auto operator<=>(const Shape&) const = default;
};
struct Replay {
    at::cuda::CUDAGraph graph;
    Tensor slots, lengths, pages, anchor, uniforms, result;
    void update(const Tensor& s,const Tensor& l,const Tensor& p,const Tensor& a,const Tensor& u) {
        slots.copy_(s);
        lengths.copy_(l);
        // The lengths and score mask exclude every address in the unused tail.
        pages.narrow(1,0,p.size(1)).copy_(p);
        anchor.copy_(a);
        uniforms.copy_(u);
    }
};
int bucket(int span) {
    if (span<=2048) return 2048;
    if (span<=8192) return 8192;
    if (span<=32768) return 32768;
    return ((span+65535)/65536)*65536;
}
}

struct Verify::Impl {
    Network& net;
    Draft* draft;
    Parallel& group;
    int limit;
    // Keep the graph budget for large verification batches. In particular,
    // a low-batch warm-up must not steal a slot from the sustained load.
    const bool high_only=[] {
        const char* value=std::getenv("CLOUDSLLM_HIGH_GRAPH7");
        return value && std::string_view(value)=="1";
    }();
    std::optional<DistributedDraft> dp;
    std::map<Shape,int> visits;
    std::map<Shape,Replay> cached;

    Impl(Network& n,Draft* d,Parallel& g,bool distributed,int graphs)
        :net(n),draft(d),group(g),limit(graphs) {
        TORCH_CHECK(graphs>=0 && graphs<=32);
        TORCH_CHECK((group.rank()==0 || distributed) == bool(draft));
        if (distributed) dp.emplace(*draft,group);
    }
    Tensor step(const Tensor& slots,const Tensor& lengths,const Tensor& pages,
                const Tensor& anchors,int span,const Tensor& coins) {
        int b = slots.numel();
        auto options=slots.options();
        net.select(slots,pages,lengths);
        auto u4=coins.narrow(1,0,4).contiguous(),u5=coins.narrow(1,4,5).contiguous();
        DraftProposal proposal;
        Tensor tokens;
        if (dp) std::tie(tokens,proposal)=dp->propose(slots,anchors,u4);
        else {
            if (draft) {
                draft->select(slots);
                proposal=draft->propose(anchors,u4);
                tokens=std::get<0>(proposal);
            } else tokens=at::empty({b,4},anchors.options());
            group.broadcast(tokens);
        }
        auto input=at::cat({anchors.view({b,1}),tokens},1);
        timing::mark(timing::Stage::draft);
        matched::boundary("begin");
        auto [logits,aux]=net.forward(input,span,true,true,false);
        matched::boundary("end");
        Tensor keep,bonus;
        if (dp) std::tie(keep,bonus)=dp->verify(logits,proposal,u5);
        else {
            if (draft) std::tie(keep,bonus)=verify_block(logits,tokens,std::get<1>(proposal),
                                                        std::get<2>(proposal),u5);
            else keep=at::empty({b},options);
            group.broadcast(keep);
        }
        timing::mark(timing::Stage::sample);
        net.commit(keep);
        timing::mark(timing::Stage::commit);
        if (dp) dp->append(slots,aux,keep);
        else if (draft) draft->append(aux,keep);
        timing::mark(timing::Stage::draft);
        if (!draft) return at::empty({0},options);
        return at::cat({keep.unsqueeze(1),tokens.to(at::kInt),bonus.to(at::kInt).unsqueeze(1)},1);
    }
};

Verify::Verify(Network& net,Draft* draft,Parallel& group,bool dp,int graphs)
    : impl_(std::make_unique<Impl>(net,draft,group,dp,graphs)) {}
Verify::~Verify() = default;

Tensor Verify::run(const Tensor& slots,const Tensor& lengths,const Tensor& pages,
                   const Tensor& anchor,int span,const Tensor& uniforms) {
    auto& m=*impl_;
    int b=slots.numel();
    TORCH_CHECK(b>=1 && b<=48 && span>0 && span<=1048576 && anchor.numel()==b &&
                anchor.scalar_type()==at::kLong && uniforms.scalar_type()==at::kFloat &&
                uniforms.sizes()==at::IntArrayRef({b,9}) && pages.size(1)==(span+63)/64);
    if (!m.limit || (m.high_only && b<30))
        return m.step(slots,lengths,pages,anchor,span,uniforms);
    Shape shape{b,bucket(span)};
    auto found=m.cached.find(shape);
    if (found==m.cached.end()) {
        // Avoid graph compilation for transient shapes during ramp-up.
        if (int(m.cached.size())>=m.limit || ++m.visits[shape] < 8)
            return m.step(slots,lengths,pages,anchor,span,uniforms);
        auto& r=m.cached.try_emplace(shape).first->second;
        r.slots=at::empty_like(slots);
        r.lengths=at::empty_like(lengths);
        r.pages=at::full({b,shape.span/64},-1,pages.options());
        r.anchor=at::empty_like(anchor);
        r.uniforms=at::empty_like(uniforms);
        r.update(slots,lengths,pages,anchor,uniforms);
        auto start=std::chrono::steady_clock::now();
        // A rendezvous ensures all peers have completed previous collectives.
        auto gate=at::ones({1},slots.options());
        m.group.reduce(gate);
        c10::cuda::getCurrentCUDAStream().synchronize();
        // The scheduler can replay shapes in any order, not just capture order.
        // Keep each graph's scratch allocations private for its lifetime.
        r.graph.capture_begin(at::cuda::graph_pool_handle());
        r.result=m.step(r.slots,r.lengths,r.pages,r.anchor,shape.span,r.uniforms);
        r.graph.capture_end();
        if (!m.group.rank()) {
            auto delta=std::chrono::duration<double>(std::chrono::steady_clock::now()-start);
            std::cerr<<"Captured real verification graph batch="<<b<<" span="<<shape.span
                     <<" seconds="<<delta.count()<<"\n";
        }
        // Capture records the kernels without executing the verification.
        r.graph.replay();
        return r.result;
    }
    auto& r=found->second;
    r.update(slots,lengths,pages,anchor,uniforms);
    r.graph.replay();
    return r.result;
}
} // namespace cloudsllm
