#include "cloudsllm/decode7_plan.hpp"

#include <cassert>
#include <vector>

using namespace cloudsllm::decode7;

int main() {
    for(int b=-1;b<=50;++b) {
        for(int t=0;t<=8;++t) {
            for(int flags=0;flags<16;++flags) {
                bool gate=flags&8;
                auto p=select(b,t,flags&1,flags&2,flags&4,gate);
                bool use=(flags&7)==7 && t==5 && b>=37 && b<=48;
                assert(p.active()==use && p.rows==(use?b*t:0));
                assert(p.exact==use && p.all==use && p.gate==(use && gate));
                int pulls=0,boundaries=0,adds=0;
                for(int i=0;i<93;++i) {
                    pulls+=p.direct(i);
                    boundaries+=p.direct(i) && i%12==0;
                    adds+=p.add(i);
                    assert(p.add(i)==(use && gate && i%12!=0));
                    assert(p.offset(i)==(use && gate && i%2 ? stage_span : 0));
                    assert(p.offset(i)+p.rows*width<=audit_offset);
                }
                assert(pulls==(use?93:0) && boundaries==(use?8:0));
                assert(adds==(use && gate?85:0));
                assert(!p.direct(-1) && !p.direct(93) && !p.add(-1) && !p.add(93));
            }
        }
    }
    assert(!select(36,5,true,true,true).active());
    assert(!select(36,5,true,true,true,true).active());
    assert(select(37,5,true,true,true,true).gate);
    assert(!select(48,5,true,true,true).gate);
    // Test-only geometry checks deliberately include unselected B=30..36.
    for(bool gate : {false,true}) for(int rows=0;rows<=245;++rows) {
        Plan p{rows,true,true,gate};
        assert(p.active()==(rows>=150 && rows<=240 && rows%5==0));
        if(!p.active()) continue;
        assert(p.threads()>0 && p.threads()<=512);
        int grid=gate?gate_blocks:blocks;
        int vec=gate?gate_unroll:unroll;
        // Include partial warps and ownership boundaries within a row.
        std::vector<int> hits(rows*7168/8);
        for(int rank=0;rank<8;++rank) {
            int first=rank*p.vectors();
            for(int j=0;j<vec;++j)
                for(int cta=0;cta<grid;++cta)
                    for(int thread=0;thread<p.threads();++thread) {
                        int idx=first+(j*grid+cta)*p.threads()+thread;
                        assert(idx<(rank+1)*p.vectors());
                        hits.at(idx)++;
                    }
        }
        for(int count:hits) assert(count==1);
    }
    assert(signal_bytes>=(64<<10)+4096);
    assert((signal_bytes%128)==0 && stride==32 && blocks<=gate_slot && gate_slot<slots);
}
