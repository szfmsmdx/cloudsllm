#pragma once

#include "cloudsllm/page_pool.hpp"
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cloudsllm {

// PagePool owns logical IDs. Only live requests pin GPU frames. A checkpoint
// can refer to an immutable full page in either tier, and multiple checkpoints
// share its host copy. The scheduler submits each plan in stream order before
// activating the next request or writing a newly reserved page.
class Residency final : public PagePool::Observer {
    using Id=PagePool::PageId;
    struct Page {
        int frame=-1, pins=0, older=-1, newer=-1;
        bool saved=false;
    };
    std::vector<Page> map_;
    std::vector<int> available_;
    int oldest_=-1, newest_=-1;
    int frames_;

    void append(int id) noexcept {
        auto& page=map_[id];
        page.older=newest_;
        if (newest_<0) oldest_=id;
        else map_[newest_].newer=id;
        newest_=id;
    }
    void unlink(int id) noexcept {
        auto& page=map_[id];
        if (page.older<0) oldest_=page.newer;
        else map_[page.older].newer=page.newer;
        if (page.newer<0) newest_=page.older;
        else map_[page.newer].older=page.older;
        page.older=page.newer=-1;
    }
    void reclaimed(Id id) noexcept override {
        if (!enabled()) return;
        auto& p=map_[id];
        if (p.frame>=0) {
            if (!p.pins) unlink(id);
            available_.push_back(p.frame);
        }
        // A later logical allocation must never read a previous owner's data.
        p=Page{};
    }
public:
    static constexpr int page_bytes=24*8*(576+128*2);
    struct Copy {
        int frame, logical;
    };
    struct Plan {
        std::vector<Copy> evict,restore;
    };

    Residency(int frames,int host_pages) : frames_(frames) {
        if (frames<1 || frames>(1<<20) || host_pages<0 || host_pages>(1<<21))
            throw std::invalid_argument("Invalid frame or host capacity");
        if (!host_pages) return;
        if (host_pages<=frames) throw std::invalid_argument("Host tier must exceed the frame count");
        map_.resize(host_pages);
        available_.reserve(frames);
        for (int i=frames-1;i>=0;--i) available_.push_back(i);
    }
    Residency(const Residency&)=delete;
    Residency& operator=(const Residency&)=delete;
    bool enabled() const { return !map_.empty(); }
    int size() const { return enabled()?int(map_.size()):frames_; }
    int frame(Id id) const {
        if (!enabled()) return int(id);
        auto& p=map_.at(id);
        if (p.frame<0 || p.pins<1) throw std::logic_error("GPU read of unpinned page");
        return p.frame;
    }
    Plan pin(std::span<const Id> pages) {
        Plan plan;
        if (!enabled()) return plan;
        // Protect the entire incoming prefix before selecting any victims.
        for (auto id:pages) {
            auto& p=map_.at(id);
            if (!p.pins++ && p.frame>=0) unlink(id);
        }
        for (auto id:pages) {
            auto& p=map_[id];
            if (p.frame>=0) continue;
            if (available_.empty()) {
                int victim=oldest_;
                if (victim<0) throw std::logic_error("Active frames exceed admission budget");
                unlink(victim);
                auto& old=map_[victim];
                if (old.pins || old.frame<0) throw std::logic_error("Invalid victim");
                if (!old.saved) plan.evict.push_back({old.frame,victim});
                old.saved=true;
                p.frame=std::exchange(old.frame,-1);
            } else {
                p.frame=available_.back();
                available_.pop_back();
            }
            if (p.saved) plan.restore.push_back({p.frame,int(id)});
        }
        return plan;
    }
    void unpin(std::span<const Id> pages) {
        if (!enabled()) return;
        for (auto id:pages) {
            auto& p=map_.at(id);
            if (p.pins<1 || p.frame<0) throw std::logic_error("Unbalanced page pin");
            if (!--p.pins) append(id);
        }
    }
};
} // namespace cloudsllm
