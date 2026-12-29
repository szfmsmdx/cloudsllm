#pragma once
#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string_view>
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

// A total of 2048 rows at 512 Ki tokens still fits in the 512 MiB
// score inbox on eight ranks. The larger mode can use full exchange.
enum class LongPrefill { conservative, medium, large };
inline LongPrefill long_prefill(std::string_view mode) {
    if (mode.empty() || mode=="0") return LongPrefill::conservative;
    if (mode=="2048") return LongPrefill::medium;
    if (mode=="4096") return LongPrefill::large;
    throw std::invalid_argument("CLOUDSLLM_LONG_PREFILL expects 0, 2048 or 4096");
}
constexpr int row_limit(int end,LongPrefill mode) {
    if (end<=262144) return 4096;
    if (mode==LongPrefill::large) return end<=524288?4096:2048;
    if (mode==LongPrefill::medium && end<=524288) return 2048;
    return 1024;
}

// Drain every tail already admitted before allowing another refill. After
// one refill, either a new tail runs or the oldest body must advance.
constexpr bool can_admit(bool empty,bool refill,bool any_tail,bool replenished) {
    return empty || (refill && !any_tail && !replenished);
}

// Only extend a burst while a single body competes with speculative
// decoders. New arrivals stop the burst; the decode ceiling bounds the
// wait for the body even if every speculative position is rejected.
enum class Overlap { off, balanced, throughput, sustained };
inline Overlap overlap(std::string_view s) {
    if (s.empty() || s=="0") return Overlap::off;
    if (s=="throughput") return Overlap::throughput;
    if (s=="sustained") return Overlap::sustained;
    if (s=="balanced") return Overlap::balanced;
    throw std::invalid_argument("CLOUDSLLM_OVERLAP5 expects 0, balanced, throughput or sustained");
}
// A prior refill has already committed us to one body advance. Keep
// that advance wide only if the current backlog fits the next refill
// in both row budget and free slots. Never extend the decode burst.
constexpr bool pressure(Overlap policy,std::size_t queued,int batch,std::size_t slots,
                        bool replenished,bool started) {
    if (!queued) return false;
    return policy!=Overlap::sustained || !replenished || !started ||
           batch<=1 || queued>=std::size_t(batch) || queued>slots;
}
constexpr bool competing(Overlap policy,int decoders,int singles,int waiting,
                         bool tail,bool queued) {
    return policy!=Overlap::off && decoders>0 && singles==0 && waiting==1 && !tail && !queued;
}
// In throughput mode, keep the regular decode gap instead of taking a
// longer burst. Only a small decode batch can share the full prefill budget.
constexpr bool widen(Overlap policy,bool shared,int decoders,int limit) {
    return shared && (policy==Overlap::balanced ||
                      ((policy==Overlap::throughput || policy==Overlap::sustained) &&
                       decoders*4<limit));
}
constexpr int shared_budget(Overlap policy,int budget,bool shared) {
    return shared && policy==Overlap::balanced ? std::min(budget,8192) : budget;
}

// One additional FIFO tail before a wide body. Move one verification pass
// forward, then spend that credit on the very next waiting tail only. Never
// let credit skip the decode opportunity between two long body chunks.
class LastCall {
    enum class State { idle, joined, verified, credit };
    State state_=State::idle;
public:
    constexpr bool available(int steps,int filled,int batch,int decoders,int limit) const {
        return state_==State::idle && steps==16384 && filled>0 && filled+2<=batch &&
               decoders>0 && (decoders+1)*4<limit;
    }
    static constexpr bool short_prompt(std::size_t length) { return length && length<=256; }
    constexpr void join() { state_=State::joined; }
    constexpr bool joined() const { return state_==State::joined; }
    constexpr bool credit() const { return state_==State::credit; }
    constexpr void decoded() {
        if (joined()) state_=State::verified;
    }
    constexpr void advanced() {
        state_=state_==State::verified ? State::credit : State::idle;
    }
    constexpr int next_gap(int regular,bool short_waiting) {
        if (credit()) {
            state_=State::idle;
            if (short_waiting && regular==1) return 0;
        }
        if (state_==State::verified) return 0;
        return joined() ? std::min(1,regular) : regular;
    }
};

// Select a rectangular slice of real prompt tokens. Never advance any row
// over padding, a snapshot boundary or the end of its own prompt.
inline Plan make_plan(std::span<const Pending> tasks,int budget,int max_rows,
                      LongPrefill mode=LongPrefill::conservative,bool wide_alone=false) {
    if (tasks.empty() || budget<1 || budget>16384 || max_rows<1 || max_rows>48)
        throw std::invalid_argument("Invalid prefill limits");
    for (auto p:tasks) if (p.start<0 || p.length<=p.start || p.length>(1<<20))
        throw std::invalid_argument("Invalid prefill state");
    // Finishing an already processed prompt first reduces time to first token.
    auto first=std::find_if(tasks.begin(),tasks.end(),[](auto p){return p.tail();});
    const auto base=first==tasks.end()?tasks.front():*first;
    // A large block is non-preemptible. Grow only a single eligible
    // body, never a tail, a padded rectangle or a block beyond the FP8 cap.
    if (wide_alone && mode==LongPrefill::large && tasks.size()==1 && !base.tail()) {
        for (int n : {16384,8192})
            if (budget>=n && base.remaining()>=n && base.start+n<=524288)
                return Plan{{0},n,false};
    }
    Plan out{{},0,base.tail()};
    int cap=budget, remaining=base.remaining();
    for (std::size_t i=0;i<tasks.size() && int(out.rows.size())<max_rows;++i) {
        auto p=tasks[i];
        if (p.tail()!=out.final) continue;
        if (out.final && p.remaining()!=base.remaining()) continue;
        // Limit temporary score storage for very long contexts and do not
        // mix a very short request with a very long history in one tile.
        if (p.start > 2*base.start+8192 || base.start > 2*p.start+8192) continue;
        int next_cap=std::min(cap,row_limit(p.start+budget,mode));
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
inline int gap(int decoders,int limit,int ceiling,bool near_finish=false) {
    if (!decoders) return 0;
    // A bounded decode burst can let the next prefill use a wide block.
    // Even at zero acceptance it cannot postpone a body beyond ceiling.
    if (near_finish) return ceiling;
    if (decoders*4<limit) return 1;
    if (decoders*2<limit) return std::min(2,ceiling);
    return ceiling;
}
} // namespace cloudsllm::schedule
