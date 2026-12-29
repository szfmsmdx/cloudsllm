#include "cloudsllm/schedule.hpp"
#include <array>
#include <cassert>
#include <random>

int main() {
    using namespace cloudsllm::schedule;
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
