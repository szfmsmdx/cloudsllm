#include "cloudsllm/residency.hpp"
#include <cassert>
#include <deque>
#include <random>
#include <set>

using namespace cloudsllm;
namespace {
struct Model {
    static constexpr int capacity=24, total=4096;
    Residency storage{capacity,total};
    PagePool pool{total,&storage};
    struct Saved {
        PagePool::Sequence seq;
        std::vector<int> data;
    };
    std::deque<Saved> snapshots;
    int gpu[capacity]{}, host[total]{};
    int spills=0,reads=0,serial=0;
    void apply(const Residency::Plan& plan) {
        std::set<int> writes;
        for (auto [frame,logical]:plan.evict) {
            assert(writes.insert(frame).second);
            host[logical]=gpu[frame];
            ++spills;
        }
        for (auto [frame,logical]:plan.restore) {
            assert(host[logical]>0);
            gpu[frame]=host[logical];
            ++reads;
        }
    }
    void check(const Saved& s) {
        auto ids=s.seq.pages();
        assert(ids.size()==s.data.size());
        for (size_t i=0;i<ids.size();++i)
            assert(gpu[storage.frame(ids[i])]==s.data[i]);
    }
    Saved restore(int index,size_t count) {
        auto& s=snapshots[index];
        count=std::min(count,s.data.size());
        Saved task{s.seq.share_prefix(count*64),{s.data.begin(),s.data.begin()+count}};
        apply(storage.pin(task.seq.pages()));
        check(task);
        return task;
    }
    void extend(Saved& s,int n,int accepted) {
        auto before=s.seq.pages().size();
        assert(s.seq.reserve(n*64));
        auto tail=s.seq.pages().subspan(before);
        auto plan=storage.pin(tail);
        // New pages can reuse a logical address without restoring stale data.
        assert(plan.restore.empty());
        apply(plan);
        for (auto page:tail) {
            gpu[storage.frame(page)]=++serial;
            s.data.push_back(serial);
        }
        s.seq.commit(accepted*64);
        s.data.resize(before+accepted);
        check(s);
    }
    void save(Saved& s) {
        snapshots.push_back({s.seq.share_prefix(s.data.size()*64),s.data});
        storage.unpin(s.seq.pages());
        s.seq.release();
    }
};
}

int main() {
    Residency direct(24,0);
    assert(!direct.enabled() && direct.frame(5)==5 && direct.size()==24);
    Model m;
    Model::Saved head{m.pool.create(),{}};
    m.extend(head,8,8);
    m.save(head);
    std::mt19937 rng(412);
    for (int i=0;i<3000;++i) {
        auto a=m.restore(rng()%m.snapshots.size(),rng()%7);
        auto b=m.restore(rng()%m.snapshots.size(),rng()%7);
        m.extend(a,6,1+rng()%6);
        m.extend(b,6,rng()%7);
        m.check(a);
        m.save(a);
        m.check(b);
        m.save(b);
        while (m.snapshots.size()>100) m.snapshots.pop_front();
    }
    assert(m.spills>100 && m.reads>100);
    m.snapshots.clear();
    assert(m.pool.free_pages()==Model::total);
    Model::Saved all{m.pool.create(),{}};
    m.extend(all,24,24);
    m.storage.unpin(all.seq.pages());
    all.seq.release();
    assert(m.pool.free_pages()==Model::total);
}
