#include "cloudsllm/schedule.hpp"
#include <array>
#include <cassert>
#include <random>

static void tail7() {
    using namespace cloudsllm::schedule;
    LastCall call;
    assert(!call.finishing(0,1) && !call.finishing(257,5) && !call.finishing(102,0));
    assert(call.finishing(102,1) && call.finishing(256,5) && !call.finishing(107,6));
    const auto policy=Overlap::sustained;
    auto pull=[&](int batch,int single,int waiting,bool tail,bool queued) {
        auto shared=competing(policy,batch,single,waiting,tail,pressure(policy,queued,4,4,true,true));
        return call.can_pull(widen(policy,shared,batch,48),16384,1,queued,1,4);
    };
    assert(pull(11,0,1,false,false) && !pull(12,0,1,false,false));
    assert(!pull(0,0,1,false,false) && !pull(2,1,1,false,false)); // single present
    assert(!pull(2,0,2,false,false) && !pull(2,0,1,true,false));
    // Even one queued prompt that does not force the body down to 4K
    // must get the FIFO admission opportunity before TAIL7.
    assert(!pressure(policy,1,4,4,true,true) && !pull(2,0,1,false,true));
    assert(!call.can_pull(true,8192,1,false,1,4));
    assert(!call.can_pull(true,16384,0,false,1,4));
    assert(!call.can_pull(true,16384,1,false,0,4));
    assert(!call.can_pull(true,16384,1,false,4,4));
    assert(!call.can_pull(true,16384,1,false,1,1));

    // LAST6 already pulled one verification: neither a second admission
    // nor an additional TAIL7 turn can charge the same body.
    call.join();
    assert(!pull(4,0,1,false,false));
    call.decoded();
    assert(!pull(4,0,1,false,false));
    call.advanced(16384);
    assert(call.next_gap(1,true)==0);
    for (int chunk=0;chunk<20;++chunk) {
        assert(pull(4,0,1,false,false));
        call.decoded(true);
        assert(!pull(4,0,1,false,false) && !call.available(16384,1,4,4,48));
        assert(call.next_gap(4,false)==0); // body must advance even with DRAIN4
        call.advanced(16384);
        assert(call.credit() && !pull(4,0,1,false,false));
        assert(call.next_gap(1,true)==0 && call.next_gap(1,true)==1);
    }
    call.decoded(true);
    call.advanced(4096); // pressure grew during verification
    assert(!call.credit() && call.next_gap(1,true)==1);
    call.decoded(true);
    call.advanced(16384);
    assert(call.next_gap(1,false)==1 && call.next_gap(1,true)==1); // expires
    call.decoded(true);
    call.advanced(16384);
    assert(call.next_gap(2,true)==2 && !call.credit());
    call.decoded(true);
    call.reset(); // body cancelled before it ran
    assert(call.next_gap(1,false)==1 && !call.credit());
    call.decoded(true);
    call.advanced(16384);
    call.reset(); // cancellation before refill cannot credit its replacement
    assert(call.next_gap(1,true)==1 && !call.credit());
    call.decoded(true);
    call.advanced(16384);
    assert(call.next_gap(0,true)==0 && !call.credit()); // no decoders left
}

static void pair7() {
    using namespace cloudsllm::schedule;
    PairWindow p;
    LastCall last;
    Pending body{4096,327784};
    const auto policy=Overlap::sustained;
    assert(p.supported(policy,4) && !p.supported(policy,3) && !p.supported(policy,8));
    assert(!p.supported(Overlap::balanced,4) && !p.supported(Overlap::throughput,4));
    auto check=[&](int b=40,bool queued=false,int single=0,int waiting=1) {
        return p.eligible(competing(policy,b,single,waiting,body.tail(),false),
                          b,queued,last.idle(),body);
    };
    assert(!check()); // even a restored prefix does not arm the interval
    p.committed(4096,false);
    assert(check(30) && check(47));
    assert(!check(29) && !check(40)); // no revival on a queue-free rebound
    p.committed(4096,false);
    assert(!check(40,true) && !check());
    p.committed(4096,false);
    assert(!check(40,false,1) && !check());
    p.committed(4096,false);
    assert(!check(40,false,0,2) && !check());
    p.committed(4096,false);
    p.reset(); // old body cancelled; no credit for a slot replacement
    assert(!check());
    p.committed(8192,false);
    assert(!check()); // not a paired block
    p.committed(4096,false);
    last.join();
    assert(!check());
    last.decoded();
    assert(last.next_gap(4,false)==0 && !check());
    last.advanced();
    p.committed(4096,false);
    assert(last.credit() && !check());
    assert(last.next_gap(1,true)==0 && !check());
    p.committed(4096,false);
    body={516096,530000};
    assert(check());
    body.start+=256;
    assert(!check()); // FP8 span
    body={4096,12288};
    p.committed(4096,false);
    assert(!check()); // the final tail must stay separate
    body={4096,327784};
    p.committed(4096,false);
    int blocks=0,verifies=0;
    while (check()) {
        for (int i=0;i<p.interval;++i) {
            assert(check());
            ++verifies;
        }
        auto plan=make_plan(std::span(&body,1),p.steps,4,LongPrefill::large,true);
        assert(!plan.final && plan.steps==8192 && plan.rows.size()==1);
        body.start+=plan.steps;
        p.committed(plan.steps,true);
        ++blocks;
    }
    assert(blocks==39 && verifies==312 && body.remaining()==4096);
}

static void wide_gap7() {
    using namespace cloudsllm::schedule;
    const auto policy=Overlap::sustained;
    const auto large=LongPrefill::large;
    assert(!PairWindow::supported(policy,4,true)); // WIDE_GAP7 wins over PAIR7
    Pending body{0,327784};
    auto high=[&](int b=40,int queued=0,bool started=true,int singles=0,int waiting=1,bool idle=true) {
        return wide_gap(policy,b,singles,waiting,queued,started,idle,body);
    };
    assert(!high(11) && !high(0));
    for (auto p:{Overlap::off,Overlap::balanced,Overlap::throughput})
        assert(!wide_gap(p,40,0,1,1,false,true,body));
    for (int b:{12,20,23,24,29,30,40,47}) {
        assert(high(b,1,false) && high(b)); // first dispatch and resumed
        assert(gap(b,48,4,!high(b))==(b<24 ? 2 : 4)); // no drain extension
        assert(!widen(policy,true,b,48)); // unchanged default policy
    }
    assert(!high(40,2,false) && !high(40,0,false)); // only self may be queued
    assert(!high(40,1) && !no_backlog(1,true)); // arrival right before dispatch
    assert(!high(40,0,true,1) && !high(40,0,true,0,2));
    assert(!high(40,0,true,0,1,false)); // pending credit
    // Even a backlog small enough to fit a future refill forbids this path.
    assert(!pressure(policy,1,40,7,true,true) && !high(40,1));
    auto width=[&](int budget=16384) {
        return make_plan(std::span(&body,1),budget,40,large,high()).steps;
    };
    assert(width()==16384 && width(8192)==8192);
    body={0,8192};
    assert(!high() && width()==4096); // final 256 tokens are a separate tail
    body={0,8193};
    assert(high() && width()==8192);
    body={0,107};
    assert(!high(40,1,false) && width()==107);
    body={507904,600000};
    assert(width()==16384);
    body.start+=256;
    assert(width()==8192);
    body.start=516096;
    assert(high() && width()==8192);
    body.start+=256;
    assert(!high() && width()==2048);
    body={0,327784};
    int passes=0;
    for (int i=0;i<20;++i) {
        assert(high(40,int(!i),i!=0));
        passes+=gap(40,48,4);
        body.start+=width();
    }
    assert(passes==80 && !high() && body.tail() && width()==104);
}

static void burst7() {
    using namespace cloudsllm::schedule;
    BurstWindow w;
    // flow7-e: the first verification starts with only part of the
    // group admitted. The other rows are present before dispatch.
    for (int initial : {23,25}) {
        std::vector<Pending> staged(19,{0,102});
        staged.resize(initial,{0,107});
        int filled=initial;
        auto extra=w.topup(staged.size(),filled,39,40,47-initial);
        assert(int(extra)==39-initial);
        staged.resize(staged.size()+extra,{0,107});
        filled+=int(extra);
        auto first=make_plan(staged,16384,40);
        assert(first.final && first.rows.size()==19 && first.steps==102);
        w.committed(staged,first,filled,40,16384);
        auto tail=std::span(staged).subspan(19);
        assert(!w.topup(tail.size(),filled,39,40,8)); // not a first rectangle
        assert(w.take(tail.size(),40,20,true));
        auto second=make_plan(tail,16384,40);
        assert(second.final && second.rows.size()==20 && second.steps==107);
        assert(!w.take(tail.size(),40,20,true));
    }
    assert(!w.topup(15,15,39,40,32)); // too few admitted
    assert(!w.topup(19,19,24,40,28)); // original 1+24
    assert(!w.topup(23,23,23,40,24)); // no additional arrivals
    assert(!w.topup(22,23,38,40,25)); // cancellation
    assert(!w.topup(23,23,39,40,0));  // no slot
    assert(!w.topup(23,23,39,23,24)); // full batch
    assert(w.topup(23,23,39,40,12)==12);
    assert(w.topup(23,23,45,40,24)==17);
    assert(w.topup(16,16,32,32,16)==16);
    // A blocked head leaves only a partial group, never a borrowed
    // second prefill while there are still queued arrivals.
    std::vector<Pending> blocked(19,{0,102});
    blocked.resize(36,{0,107});
    w.committed(blocked,make_plan(blocked,16384,40),36,37,16384);
    assert(!w.take(17,37,20,true));
    // flow7-c: one existing decoder, 19 fresh 102-token and 20 fresh
    // 107-token prompts admitted together; no new requests needed.
    std::vector<Pending> group(19,{0,102});
    group.resize(39,{0,107});
    auto arm=[&](int filled=39,int budget=16384) {
        auto first=make_plan(group,budget,40);
        w.committed(group,first,filled,40,budget);
    };
    arm();
    assert(gap(20,48,4)==2 && w.take(20,40,20,true));
    assert(!w.take(20,40,20,true)); // never chain a third turn
    std::span<const Pending> rest=std::span(group).subspan(19);
    auto follow=make_plan(rest,16384,40);
    assert(follow.final && follow.steps==107 && follow.rows.size()==20);
    w.committed(rest,follow,39,40,16384);
    assert(!w.take(20,40,20,true));
    arm();
    assert(!w.take(19,39,19,true)); // pending cancellation
    assert(!w.take(20,40,20,true)); // replacement cannot inherit
    arm();
    assert(!w.take(20,39,20,true)); // running cancellation/finish
    arm();
    assert(!w.take(20,40,21,true)); // additional FIFO arrival
    arm();
    assert(!w.take(20,40,20,false)); // last call, credit or single
    arm(20);
    assert(!w.take(20,40,20,true)); // not one admission
    for (Pending p:std::array<Pending,4>{{{0,108},{256,363},{0,327784},{1,108}}}) {
        group.back()=p;
        arm();
        assert(!w.take(20,40,20,true));
    }
    group.back()={0,107};
    group.front()={256,358}; // even first rectangle must be fresh
    arm();
    assert(!w.take(20,40,20,true));
    group.front()={0,102};
    for (int i=19;i<39;++i) group[i].length=256;
    arm();
    assert(!w.take(20,40,20,true)); // 5120 > row cap
    group.resize(34);
    arm(34);
    assert(!w.take(15,40,15,true)); // small remaining group
    group.assign(15,{0,102});
    group.resize(35,{0,107});
    arm(35);
    assert(!w.take(20,40,20,true)); // small first group
}

static void fifo7() {
    using namespace cloudsllm::schedule;
    const auto large=LongPrefill::large;
    std::vector<Pending> pending{{0,52001},{0,32},{0,18001},{524288,634437}};
    auto ordinary=make_plan(pending,16384,40,large);
    assert(ordinary.final && ordinary.rows.front()==1);
    auto head=make_plan(pending,16384,40,large,false,PrefillOrder::fifo);
    assert(!head.final && head.steps==16384 && head.rows.size()==1 && head.rows.front()==0);
    int consumed=0;
    while (!pending.empty()) {
        auto p=make_plan(pending,16384,40,large,false,PrefillOrder::fifo);
        auto& row=pending.front();
        assert(p.rows.size()==1 && p.rows.front()==0 && p.steps>0 && p.steps<=row.remaining());
        if (row.start>=524288) assert(p.steps<=2048);
        if (p.steps>=8192) assert(row.start+p.steps<=524288);
        row.start+=p.steps;
        consumed+=p.steps;
        assert(p.final==(row.start==row.length));
        if (p.final) pending.erase(pending.begin());
    }
    assert(consumed==52001+32+18001+634437-524288);
    pending={{0,32768},{0,32768}};
    auto limited=make_plan(pending,4096,40,large,false,PrefillOrder::fifo);
    assert(limited.steps==4096 && !limited.final);
}

int main() {
    using namespace cloudsllm::schedule;
    fifo7();
    tail7();
    pair7();
    wide_gap7();
    burst7();
    assert(gap(0,48,4)==0 && gap(1,48,4)==1 && gap(12,48,4)==2 && gap(47,48,4)==4);
    assert(gap(0,48,4,true)==0 && gap(1,48,4,true)==4 && gap(3,48,2,true)==2);
    {
        const auto mix=overlap("balanced");
        assert(overlap("")==Overlap::off && overlap("0")==Overlap::off);
        try { (void)overlap("invalid"); assert(false); } catch (const std::invalid_argument&) {}
        assert(competing(mix,2,0,1,false,false));
        assert(!competing(Overlap::off,2,0,1,false,false));
        assert(!competing(mix,2,0,1,false,true)); // arrival
        assert(!competing(mix,2,0,1,true,false)); // tail
        assert(!competing(mix,2,0,2,false,false));
        assert(!competing(mix,2,1,1,false,false));
        assert(!competing(mix,0,0,1,false,false));
        assert(shared_budget(mix,16384,false)==16384);
        assert(shared_budget(mix,16384,true)==8192);
        assert(shared_budget(mix,4096,true)==4096);
        const auto speed=overlap("throughput");
        assert(shared_budget(speed,16384,true)==16384);
        assert(widen(speed,true,11,48) && !widen(speed,true,12,48));
        assert(!widen(speed,false,1,48) && !widen(mix,false,1,48));
        assert(widen(mix,true,5,48));
        const auto flow=overlap("sustained");
        assert(widen(flow,true,11,48) && !widen(flow,true,12,48));
        assert(!pressure(flow,3,4,3,true,true)); // exactly one refill
        assert(pressure(flow,4,4,4,true,true));
        assert(pressure(flow,2,4,1,true,true));
        assert(pressure(flow,1,1,4,true,true));
        assert(pressure(flow,1,4,4,true,false));
        assert(pressure(flow,1,4,4,false,true));
        assert(pressure(speed,1,4,4,true,true));
        assert(!pressure(mix,0,4,0,true,true));
        // The gap is a ceiling, independent of the actual accepted count.
        for (int i=1;i<=47;++i) assert(gap(i,48,4,competing(mix,i,0,1,false,false))==4);
    }
    std::array<Pending,4> same;
    same.fill({0,4085});
    auto a=make_plan(same,2048,4);
    assert(a.rows.size()==4 && a.steps==512 && !a.final);
    same[2]={3840,4085};
    auto b=make_plan(same,2048,4);
    assert(b.rows.size()==1 && b.rows[0]==2 && b.steps==245 && b.final);
    const auto medium=long_prefill("2048"),large=long_prefill("4096");
    assert(long_prefill("")==long_prefill("0"));
    try { (void)long_prefill("4097"); assert(false); } catch (const std::invalid_argument&) {}
    same.fill({327680,500000});
    assert(make_plan(same,4096,1).steps==1024);
    assert(make_plan(same,4096,1,medium).steps==2048);
    assert(make_plan(same,4096,1,large).steps==4096);
    assert(make_plan(same,4096,4,medium).steps==512);
    assert(row_limit(262144,long_prefill("0"))==4096);
    assert(row_limit(524288,medium)==2048 && row_limit(524289,medium)==1024);
    assert(row_limit(524288,large)==4096 && row_limit(1048576,large)==2048);
    {
        std::array<Pending,1> single{{{327680,360449}}};
        assert(make_plan(single,16384,4,large).steps==4096);
        assert(make_plan(single,16384,4,large,true).steps==16384);
        assert(make_plan(single,8192,4,large,true).steps==8192);
        assert(make_plan(single,16384,4,medium,true).steps==2048);
        assert(make_plan(same,16384,4,large,true).steps==1024);
        single.front()={516096,530000};
        assert(make_plan(single,16384,4,large,true).steps==8192);
        single.front()={524288,550000};
        assert(make_plan(single,16384,4,large,true).steps==2048);
        single.front()={4096,12288};
        assert(make_plan(single,16384,4,large,true).steps==4096);
        single.front()={12032,12288};
        auto tail=make_plan(single,16384,4,large,true);
        assert(tail.final && tail.steps==256);
        // Every body piece covers new tokens and ends at a reusable page.
        for (int limit : {8192,16384}) {
            single.front()={0,327784};
            int chunks=0;
            while (!single.front().tail()) {
                auto plan=make_plan(single,limit,4,large,true);
                assert(!plan.final && plan.steps==limit);
                single.front().start+=plan.steps;
                ++chunks;
            }
            assert(chunks==327680/limit);
            assert(make_plan(single,limit,4,large,true).steps==104);
        }
    }
    assert(can_admit(true,false,false,true) && !can_admit(false,false,false,false));
    assert(can_admit(false,true,false,false) && !can_admit(false,true,true,false));
    assert(!can_admit(false,true,false,true));
    {
        LastCall late;
        assert(late.available(16384,1,4,10,48));
        assert(late.available(16384,2,4,3,48));
        assert(!late.available(16384,3,4,3,48)); // body plus three is full
        assert(!late.available(16384,1,2,3,48));
        assert(!late.available(16384,0,4,3,48));
        assert(!late.available(16384,1,4,11,48)); // would hit decoder limit
        assert(!late.available(8192,1,4,1,48));
        assert(!late.available(4096,1,4,2,48));
        assert(!late.short_prompt(0) && !late.short_prompt(257));
        for (int n: {1,102,107,256}) {
            assert(late.short_prompt(n));
            std::array<Pending,2> pair{{{16384,327784},{0,n}}};
            auto tail=make_plan(pair,16384,4,large);
            assert(tail.final && tail.rows.size()==1 && tail.rows[0]==1 && tail.steps==n);
        }
        // Continuous short arrivals: a single extra FIFO request, one
        // decode at most and the next body is due even with drain enabled.
        std::array<Pending,1> body{{{16384,327784}}};
        for (int chunk=1;chunk<20;++chunk) {
            auto plan=make_plan(body,16384,4,large,true);
            assert(late.available(plan.steps,1,4,3,48));
            late.join();
            assert(late.joined() && !late.available(16384,1,4,3,48));
            assert(late.next_gap(4,false)==1);
            late.decoded();
            assert(!late.available(16384,1,4,3,48));
            assert(late.next_gap(4,false)==0);
            body.front().start+=plan.steps;
            late.advanced();
            assert(late.credit());
            assert(late.next_gap(1,true)==0); // moved before this wide block
            assert(!late.credit() && late.next_gap(1,true)==1);
        }
        assert(body.front().tail() && body.front().remaining()==104);
        late.join();
        late.decoded();
        late.advanced();
        assert(late.next_gap(1,false)==1); // never skip between wide blocks
        assert(late.next_gap(1,true)==1); // expired credit cannot be reused
        late.join();
        assert(late.next_gap(0,false)==0); // all decoders left
        late.advanced();
        assert(!late.credit());
    }
    // With a continuous stream of one-token arrivals, the oldest body still
    // advances after at most one intervening batch of tails.
    Pending oldest{327680,393217};
    bool filled=false;
    for (int step=0;!oldest.tail();++step) {
        assert(step<64);
        std::vector<Pending> waiting{oldest};
        if (can_admit(false,true,false,filled)) {
            waiting.resize(4,Pending{0,1});
            filled=true;
        }
        auto p=make_plan(waiting,4096,4,medium);
        if (p.final) {
            assert(p.rows.size()==3 && p.rows.front()==1);
        } else {
            assert(p.rows.front()==0 && p.steps==2048);
            oldest.start+=p.steps;
            filled=false;
        }
    }
    std::mt19937 rng(23921);
    for (int run=0;run<600;++run) {
        std::vector<Pending> requests;
        int n=1+rng()%48;
        int64_t pending=0;
        for (int i=0;i<n;++i) {
            int start=(rng()%4064)*256;
            int length=start+1+rng()%8000;
            requests.push_back({start,length});
            pending+=length-start;
        }
        while (!requests.empty()) {
            int budget=64+rng()%8000, limit=1+rng()%48;
            auto mode=static_cast<LongPrefill>(run%3);
            auto p=make_plan(requests,budget,limit,mode);
            assert(!p.rows.empty() && p.steps>0 && int(p.rows.size())<=limit);
            assert(int(p.rows.size())*p.steps<=budget);
            std::size_t next=0;
            for (auto index:p.rows) {
                assert(index>=next && index<requests.size());
                next=index+1;
                auto& r=requests[index];
                assert(p.steps<=r.remaining());
                assert(int(p.rows.size())*p.steps<=row_limit(r.start+budget,mode));
                r.start+=p.steps;
                pending-=p.steps;
                assert((r.start==r.length)==p.final);
            }
            std::erase_if(requests,[](auto r){return r.start==r.length;});
        }
        assert(!pending);
    }
}
