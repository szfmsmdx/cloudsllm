#pragma once
#include "cloudsllm/page_pool.hpp"
#include "cloudsllm/wire.hpp"
#include <list>
#include <iterator>
#include <optional>

namespace cloudsllm {

// Page references and recurrent checkpoints are evicted together. All calls
// are serialized on the scheduling thread. The backend copies the slot before
// the next scheduling action may reuse it.
class PrefixCache {
    using Tokens = std::span<const wire::Word>;
    struct Entry {
        std::vector<wire::Word> ids;
        PagePool::Sequence prefix;
        int slot;
        bool extended=false;
    };
    std::list<Entry> entries_;
    std::vector<int> free_;
public:
    struct Hit {
        PagePool::Sequence pages;
        int slot;
    };
    PrefixCache(int first, int count,int host_count=0) {
        if (first<0 || count<0 || first>240 || count>240-first || host_count<0 || host_count>2048)
            throw std::invalid_argument("Invalid checkpoint range");
        for (int i=count+host_count-1; i>=0; --i) free_.push_back(first+i);
    }
    std::optional<Hit> lookup(Tokens tokens) {
        auto best = entries_.end();
        std::size_t length = 0;
        for (auto i=entries_.begin(); i!=entries_.end(); ++i) {
            auto n = i->ids.size();
            // Recompute at least the last token to obtain next-token logits.
            if (n <= length || n >= tokens.size()) continue;
            if (i->ids.back()==tokens[n-1] &&
                std::equal(i->ids.begin(),i->ids.end(),tokens.begin())) {
                best=i;
                length=n;
            }
        }
        if (!length) return std::nullopt;
        entries_.splice(entries_.begin(),entries_,best);
        return Hit{best->prefix.share_prefix(length),best->slot};
    }
    bool evict() {
        if (entries_.empty()) return false;
        // Prefer a superseded checkpoint to the only checkpoint of another
        // session. Retain old versions for forks until pressure exists.
        auto victim=std::find_if(entries_.rbegin(),entries_.rend(),
                                 [](const Entry& e) {return e.extended;});
        auto it=victim==entries_.rend()?std::prev(entries_.end()):std::prev(victim.base());
        free_.push_back(it->slot);
        entries_.erase(it);
        return true;
    }
    template<class Copy>
    bool save(Tokens ids, const PagePool::Sequence& seq, Copy copy,int parent=-1) {
        if (ids.empty() || ids.size()%PagePool::page_tokens ||
            ids.size()!=seq.committed_tokens() || seq.reserved_tokens())
            throw std::invalid_argument("Checkpoint must match a complete page boundary");
        for (auto i=entries_.begin(); i!=entries_.end(); ++i) {
            if (i->ids.size()==ids.size() && std::equal(i->ids.begin(),i->ids.end(),ids.begin())) {
                entries_.splice(entries_.begin(),entries_,i);
                return false;
            }
        }
        if (parent>=0) {
            for (auto& old:entries_) if (old.slot==parent) {
                // That slot may have been recycled since the original lookup.
                if (old.ids.size()<ids.size() && std::equal(old.ids.begin(),old.ids.end(),ids.begin()))
                    old.extended=true;
                break;
            }
        }
        if (free_.empty() && !evict()) return false;
        int slot=free_.back();
        auto prefix=seq.share_prefix(ids.size());
        copy(slot);
        entries_.push_front(Entry{{ids.begin(),ids.end()},std::move(prefix),slot});
        free_.pop_back();
        return true;
    }
    std::size_t size() const { return entries_.size(); }
};

} // namespace cloudsllm
