#include "cloudsllm/prefix.hpp"
#include <cassert>

int main() {
    using namespace cloudsllm;
    PagePool pool(5);
    PrefixCache cache(48,2);
    auto a = pool.create();
    std::vector<wire::Word> x(192,7);
    auto ids = std::span<const wire::Word>(x);
    int slot=-1;
    auto copy=[&](int n){slot=n;};
    assert(a.reserve(64));
    a.commit(64);
    assert(cache.save(ids.first(64),a,copy) && slot==48);
    assert(!cache.save(ids.first(64),a,copy));
    assert(!cache.lookup(ids.first(64)));
    assert(a.reserve(64));
    a.commit(64);
    assert(cache.save(ids.first(128),a,copy) && slot==49);
    auto hit=cache.lookup(ids);
    assert(hit && hit->slot==49 && hit->pages.committed_tokens()==128);
    x[92]=42;
    assert(cache.lookup(ids)->slot==48);
    x[2]=0;
    assert(!cache.lookup(ids));
    assert(a.reserve(64));
    a.commit(64);
    assert(cache.save(ids,a,copy) && slot==49);
    assert(cache.size()==2);
    a.release();
    assert(cache.evict() && cache.evict() && !cache.evict());
    assert(pool.free_pages()==3);
    assert(hit->pages.reserve(5));
    hit->pages.commit(2);
    assert(hit->pages.committed_tokens()==130);
    hit.reset();
    assert(pool.free_pages()==5);

    // One GPU slot and one host slot. Extend the most recent checkpoint
    // when full. Keep the only root of the other session, despite its age.
    PrefixCache mixed(48,1,1);
    auto first=pool.create(),second=pool.create();
    auto input1=std::vector<wire::Word>(65,1);
    auto input2=std::vector<wire::Word>(129,2);
    assert(first.reserve(64) && second.reserve(64));
    first.commit(64);
    second.commit(64);
    assert(mixed.save(std::span(input1).first(64),first,copy) && slot==48);
    assert(mixed.save(std::span(input2).first(64),second,copy) && slot==49);
    auto parent=mixed.lookup(input2);
    assert(parent && parent->slot==49);
    assert(second.reserve(64));
    second.commit(64);
    assert(mixed.save(std::span(input2).first(128),second,copy,parent->slot));
    assert(slot==49 && mixed.lookup(input1)->slot==48);
    assert(mixed.lookup(input2)->pages.committed_tokens()==128);
    assert(!mixed.lookup(std::span(input2).first(128)));
}
