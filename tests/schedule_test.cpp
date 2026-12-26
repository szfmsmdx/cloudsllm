#include "cloudsllm/schedule.hpp"
#include <array>
#include <cassert>
#include <random>

int main() {
    using namespace cloudsllm::schedule;
    assert(gap(0,48,4)==0 && gap(1,48,4)==1 && gap(12,48,4)==2 && gap(47,48,4)==4);
    std::array<Pending,4> same;
    same.fill({0,4085});
    auto a=make_plan(same,2048,4);
    assert(a.rows.size()==4 && a.steps==512 && !a.final);
    same[2]={3840,4085};
    auto b=make_plan(same,2048,4);
    assert(b.rows.size()==1 && b.rows[0]==2 && b.steps==245 && b.final);
    std::mt19937 rng(23921);
    for (int run=0;run<600;++run) {
        std::vector<Pending> requests;
        int n=1+rng()%48;
        int64_t pending=0;
        for (int i=0;i<n;++i) {
            int start=(rng()%1024)*256;
            int length=start+1+rng()%8000;
            requests.push_back({start,length});
            pending+=length-start;
        }
        while (!requests.empty()) {
            int budget=64+rng()%8000, limit=1+rng()%48;
            auto p=make_plan(requests,budget,limit);
            assert(!p.rows.empty() && p.steps>0 && int(p.rows.size())<=limit);
            assert(int(p.rows.size())*p.steps<=budget);
            std::size_t next=0;
            for (auto index:p.rows) {
                assert(index>=next && index<requests.size());
                next=index+1;
                auto& r=requests[index];
                assert(p.steps<=r.remaining());
                r.start+=p.steps;
                pending-=p.steps;
                assert((r.start==r.length)==p.final);
            }
            std::erase_if(requests,[](auto r){return r.start==r.length;});
        }
        assert(!pending);
    }
}
