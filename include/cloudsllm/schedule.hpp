#pragma once
#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace cloudsllm::schedule {

// The start position is the exact length of the restored recurrent state.
// The last 1..256 tokens are kept after a reusable page-aligned checkpoint.
struct Pending {
    int start, length;
    int boundary() const { return (length-1)/256*256; }
    bool tail() const { return start>=boundary(); }
    int remaining() const { return (tail()?length:boundary())-start; }
};
struct Plan {
    std::vector<std::size_t> rows;
    int steps;
    bool final;
};

// Select a rectangular slice of real prompt tokens. Never advance any row
// over padding, a snapshot boundary or the end of its own prompt.
inline Plan make_plan(std::span<const Pending> tasks,int budget,int max_rows) {
    if (tasks.empty() || budget<1 || budget>16384 || max_rows<1 || max_rows>48)
        throw std::invalid_argument("Invalid prefill limits");
    for (auto p:tasks) if (p.start<0 || p.length<=p.start || p.length>(1<<20))
        throw std::invalid_argument("Invalid prefill state");
    // Finishing an already processed prompt first reduces time to first token.
    auto first=std::find_if(tasks.begin(),tasks.end(),[](auto p){return p.tail();});
    const auto base=first==tasks.end()?tasks.front():*first;
    Plan out{{},0,base.tail()};
    int cap=budget, remaining=base.remaining();
    for (std::size_t i=0;i<tasks.size() && int(out.rows.size())<max_rows;++i) {
        auto p=tasks[i];
        if (p.tail()!=out.final) continue;
        if (out.final && p.remaining()!=base.remaining()) continue;
        // Limit temporary score storage for very long contexts and do not
        // mix a very short request with a very long history in one tile.
        if (p.start > 2*base.start+8192 || base.start > 2*p.start+8192) continue;
        int next_cap=std::min(cap,(p.start+budget>262144)?1024:4096);
        int next_min=std::min(remaining,p.remaining());
        int share=next_cap/int(out.rows.size()+1);
        if (!out.rows.empty() && share<std::min(next_min,256)) continue;
        if (out.final && !out.rows.empty() && share<next_min) continue;
        out.rows.push_back(i);
        cap=next_cap;
        remaining=next_min;
    }
    out.steps=std::min(remaining,cap/int(out.rows.size()));
    if (!out.final && out.steps>=256) out.steps=out.steps/256*256;
    out.final=out.final && out.steps==base.remaining();
    return out;
}

// Keep decode moving during long prefill. Admit useful prompt work sooner
// when the batch is small. Gap is measured in completed decode passes.
inline int gap(int decoders,int limit,int ceiling) {
    if (!decoders) return 0;
    if (decoders*4<limit) return 1;
    if (decoders*2<limit) return std::min(2,ceiling);
    return ceiling;
}
} // namespace cloudsllm::schedule
