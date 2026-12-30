#include "cloudsllm/stripe7.hpp"

#include <algorithm>
#include <array>
#include <cassert>

using namespace cloudsllm::dcp::stripe7;

int main() {
    for (int b=1;b<=49;++b) {
        for (int t:{1,4,5,6,8192,16384})
            for (int span:{2047,2048,2049,32768,720901,1048576})
                for (int flags=0;flags<8;++flags) {
                    bool yes=flags==7 && t==5 && b>=8 && b<=48 && span>2048;
                    assert(eligible(flags&1,b,t,span,flags&2,flags&4)==yes);
                }
        if (b<8 || b>48) continue;
        int rows=5*b, n=(rows+7)/8;
        for (int rank=0;rank<8;++rank) {
            int live=0;
            for (int j=0;j<n;++j) {
                int q=query(rank,j);
                assert(q>=0 && q<8*n && slot(q)==j && owner(q)==rank);
                live+=q<rows;
            }
            assert(live==n || live==n-1);
        }
        for (int batch=0;batch<b;++batch) {
            std::array<bool,8> seen{};
            for (int t=0;t<5;++t) {
                int q=5*batch+t;
                assert(!seen[owner(q)] && query(owner(q),slot(q))==q);
                seen[owner(q)]=true;
            }
        }
    }
    // The CTA exit must not skip any sender's last partial page. The same
    // minimum applies to padded queries, for which end is zero.
    assert(width(0)==256);
    for (int past=0;past<=(1<<20)-5;++past) {
        int limit=(width(past+5)+127)/128*128;
        for (int t=0;t<5;++t) {
            int end=past+t+1;
            assert(width(end)==std::max(256,((end+63)>>6)*8));
            assert(width(end)<=limit && width(end)%8==0 && width(end)*8>=end);
        }
    }
}
