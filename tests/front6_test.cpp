#include "cloudsllm/front6.hpp"
#include <cassert>
#include <initializer_list>

using cloudsllm::front6::Panel;

int main() {
    for(int n=1;n<=16384;++n) {
        Panel p{n};
        assert(p.supported(16384)==(n==8192 || n==16384));
        assert(p.supported(8192)==(n==8192));
        assert(!p.supported(4096));
    }
    for(int n:{8192,16384}) {
        Panel p{n};
        const int count=n*3584, rows=n/8;
        // Derive all byte ranges from the BF16 source/destination contract.
        assert(p.q()==count*2 && p.end()<count*6);
        assert(p.q(8)==p.scales() && p.scales(8)==p.ids());
        assert(p.ids(8)==p.weights() && p.weights(8)==p.end());
        for(int r=0;r<8;++r) {
            assert(p.q(r)==2*count+r*rows*3584);
            assert(p.scales(r)==3*count+r*rows*112);
            assert(p.ids(r)==3*count+count/32+r*rows*16*8);
            assert(p.weights(r)==3*count+count/32+n*16*8+r*rows*16*4);
            for(int start:{p.q(r),p.scales(r),p.ids(r),p.weights(r)}) assert(!(start%16));
        }
        // Neither kernel has a scalar tail; each active warp is full.
        assert(!(rows*4%128) && !(rows*224%32) && !(Panel::threads%32));
        int work=0;
        constexpr int stride=Panel::blocks*Panel::threads;
        for(int i=0;i<stride;++i)
            for(int j=i;j<rows*224;j+=stride) ++work;
        assert(work==rows*224);
    }
}
