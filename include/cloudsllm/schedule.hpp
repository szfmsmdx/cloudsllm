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

// An admitted body counts as queued until its first dispatch. Never
// discount any other request, even one that fits the next refill.
constexpr bool no_backlog(std::size_t queued,bool started) {
    return queued==std::size_t(!started);
}
inline bool wide_gap(Overlap policy,int decoders,int singles,int waiting,std::size_t queued,
                     bool started,bool idle,Pending body) {
    return policy==Overlap::sustained && decoders>=12 && idle &&
           competing(policy,decoders,singles,waiting,body.tail(),!no_backlog(queued,started)) &&
           body.remaining()>=8192 && body.start+8192<=524288;
}

// A FIFO admission (LAST6) or a nearly complete short output (TAIL7) can
// move one verification pass before a wide body. Both use the same credit:
// spend it on the very next waiting tail, never between two body chunks.
class LastCall {
    enum class State { idle, joined, verified, tail_verified, credit };
    State state_=State::idle;
public:
    // The pending body can disappear on disconnect. Never pass an unused
    // verification or credit to a replacement admitted into the same slot.
    constexpr void reset() { state_=State::idle; }
    constexpr bool idle() const { return state_==State::idle; }
    constexpr bool available(int steps,int filled,int batch,int decoders,int limit) const {
        return state_==State::idle && steps==16384 && filled>0 && filled+2<=batch &&
               decoders>0 && (decoders+1)*4<limit;
    }
    static constexpr bool short_prompt(std::size_t length) { return length && length<=256; }
    static constexpr bool finishing(std::size_t prompt,std::size_t remaining) {
        return short_prompt(prompt) && remaining && remaining<=5;
    }
    // The candidate must already be a legal shared 16K plan. Even a
    // backlog that fits the next refill takes priority over an extra pass.
    constexpr bool can_pull(bool shared,int steps,int filled,bool queued,int rounds,int ceiling) const {
        return state_==State::idle && shared && steps==16384 && filled>0 &&
               !queued && rounds>0 && rounds<ceiling;
    }
    constexpr void join() { state_=State::joined; }
    constexpr bool joined() const { return state_==State::joined; }
    constexpr bool credit() const { return state_==State::credit; }
    constexpr void decoded(bool pulled=false) {
        if (joined()) state_=State::verified;
        else if (pulled && state_==State::idle) state_=State::tail_verified;
    }
    constexpr void advanced(int steps=16384) {
        // If new pressure shrank the planned 16K block after TAIL7, expire
        // its credit instead of skipping a turn on a different plan.
        bool earn=state_==State::verified || (state_==State::tail_verified && steps==16384);
        state_=earn ? State::credit : State::idle;
    }
    constexpr int next_gap(int regular,bool short_waiting) {
        if (credit()) {
            state_=State::idle;
            if (short_waiting && regular==1) return 0;
        }
        if (state_==State::verified || state_==State::tail_verified) return 0;
        return joined() ? std::min(1,regular) : regular;
    }
};

// At high batch, trade two (four verifies + 4K) intervals for one
// (eight verifies + 8K). Never wait for the batch to fill. Any intervening
// admission, cancellation of the body or loss of eligibility disarms it.
class PairWindow {
    bool armed_=false;
public:
    static constexpr int interval=8;
    static constexpr int steps=8192;
    static constexpr bool supported(Overlap policy,int ceiling,bool regular_gap=false) {
        // WIDE_GAP7 takes precedence: never trade a wider block for more waits.
        return !regular_gap && policy==Overlap::sustained && ceiling==4;
    }
    constexpr void committed(int count,bool paired) {
        armed_=count==4096 || (paired && count==steps);
    }
    constexpr void reset() { armed_=false; }
    bool eligible(bool shared,int decoders,bool queued,bool idle,Pending body) {
        armed_=armed_ && shared && decoders>=30 && !queued && idle && !body.tail() &&
               body.remaining()>=steps && body.start+steps<=524288;
        return armed_;
    }
};

enum class PrefillOrder { grouped, fifo };

// Select a rectangular slice of real prompt tokens. Never advance any row
// over padding, a snapshot boundary or the end of its own prompt.
inline Plan make_plan(std::span<const Pending> tasks,int budget,int max_rows,
                      LongPrefill mode=LongPrefill::conservative,bool wide_alone=false,
                      PrefillOrder order=PrefillOrder::grouped) {
    if (tasks.empty() || budget<1 || budget>16384 || max_rows<1 || max_rows>48)
        throw std::invalid_argument("Invalid prefill limits");
    for (auto p:tasks) if (p.start<0 || p.length<=p.start || p.length>(1<<20))
        throw std::invalid_argument("Invalid prefill state");
    // FIFO is a control for the cost of splitting the token budget between
    // prompts. Keep checkpoint boundaries and long-context limits unchanged.
    if (order==PrefillOrder::fifo) {
        tasks=tasks.first(1);
        wide_alone=true;
    }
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

// Two large rectangles from the same admission may run back-to-back.
// Only arm for a complete first rectangle and one complete, uniform
// remainder. The pending/active counts are checked before any new admission.
class BurstWindow {
    std::size_t pending_=0,active_=0;
public:
    static constexpr std::size_t minimum=16;
    // Admissions can precede a decode interval. At the first dispatch
    // only, include short arrivals already queued during that interval.
    // queued includes the unstarted group; never wait for missing rows.
    static constexpr std::size_t topup(std::size_t pending,int filled,std::size_t queued,
                                       std::size_t batch,std::size_t slots) {
        if (pending<minimum || int(pending)!=filled || pending>=batch || queued<=pending) return 0;
        const auto extra=std::min({queued-pending,batch-pending,slots});
        return pending+extra>=2*minimum ? extra : 0;
    }
    void committed(std::span<const Pending> group,const Plan& first,int filled,
                   std::size_t active,int budget) {
        pending_=0;
        if (!first.final || first.rows.size()<minimum || int(group.size())!=filled ||
            group.size()<first.rows.size()+minimum) return;
        int length=0;
        for (std::size_t i=0;i<group.size();++i) {
            if (group[i].start || !LastCall::short_prompt(group[i].length)) return;
            if (std::find(first.rows.begin(),first.rows.end(),i)!=first.rows.end()) continue;
            if (length && length!=group[i].length) return;
            length=group[i].length;
        }
        auto left=group.size()-first.rows.size();
        // All rows start at 0, so make_plan's only remaining limit is
        // the per-rectangle row budget. The group already fits max_rows.
        if (int(left)*length>std::min(budget,row_limit(budget,LongPrefill::conservative))) return;
        pending_=left;
        active_=active;
    }
    bool take(std::size_t pending,std::size_t active,std::size_t queued,bool idle) {
        bool ready=pending_ && idle && pending==pending_ && active==active_ && queued==pending;
        pending_=0; // expires even on cancellation, pressure, or credit
        return ready;
    }
};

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
