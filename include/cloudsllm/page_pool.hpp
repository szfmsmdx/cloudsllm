#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cloudsllm {

// Host-side KV page IDs for one scheduler. Serialize all access, including
// destruction. The caller owns KV storage and must finish all accesses to
// rejected or released slots before making them reusable. Recurrent states
// need their own checkpoints and are outside this allocator.
class PagePool {
public:
    using PageId = std::uint32_t;
    static constexpr std::size_t page_tokens = 64;
    // Optional per-pool observer must outlive all sequences. Only final
    // release, including speculative tail rollback, invalidates a mapping.
    struct Observer {
        virtual void reclaimed(PageId id) noexcept = 0;
    protected:
        ~Observer() = default;
    };

private:
    struct State {
        Observer* observer;
        State(std::size_t count, Observer* o) : observer(o) {
            if (count > std::numeric_limits<PageId>::max()) {
                throw std::length_error("Too many KV pages");
            }
            refs.resize(count);
            free.reserve(count);  // Returning a page never allocates.
            while (count) free.push_back(static_cast<PageId>(--count));
        }

        std::vector<std::size_t> refs;
        std::vector<PageId> free;
    };

    std::shared_ptr<State> state_;

public:
    // A move-only handle keeps the allocator metadata alive independently
    // of the pool facade. Destruction releases committed and pending pages.
    class Sequence {
    public:
        Sequence(const Sequence&) = delete;
        Sequence& operator=(const Sequence&) = delete;
        Sequence(Sequence&&) noexcept = default;
        Sequence& operator=(Sequence&& other) noexcept {
            if (this != &other) {
                release();
                state_ = std::move(other.state_);
                pages_ = std::move(other.pages_);
                committed_ = other.committed_;
                pending_ = other.pending_;
            }
            return *this;
        }
        ~Sequence() { release(); }

        // Only full committed pages are immutable. Each branch gets its own
        // tail on the next append, so shared pages never need copy-on-write.
        Sequence share_prefix(std::size_t tokens) const {
            check_live();
            if (tokens > committed_ || tokens % page_tokens != 0) {
                throw std::invalid_argument("Expected a page-aligned committed prefix");
            }
            return Sequence(state_, pages().first(tokens / page_tokens));
        }

        // Reserve append slots [committed, committed + tokens). Capacity
        // failure leaves both the sequence and the pool unchanged.
        [[nodiscard]] bool reserve(std::size_t tokens) {
            check_live();
            if (pending_) throw std::logic_error("Reservation already active");
            if (!tokens) throw std::invalid_argument("Empty reservation");
            if (tokens > std::numeric_limits<std::size_t>::max() - committed_) return false;
            const auto needed = pages_for(committed_ + tokens);
            if (needed - pages_.size() > state_->free.size()) return false;

            // Grow the table before taking any IDs. Avoid a reallocation
            // for every additional page during long autoregressive decodes.
            if (needed > pages_.capacity()) {
                pages_.reserve(std::max(needed, pages_.capacity() * 2));
            }
            while (pages_.size() < needed) {
                const auto id = state_->free.back();
                state_->free.pop_back();
                state_->refs[id] = 1;
                pages_.push_back(id);
            }
            pending_ = tokens;
            return true;
        }

        // Count only materialized KV slots from this reservation. commit(0)
        // cancels it. A partially used tail retains its page, but rejected
        // slots are logically invalid and must be overwritten before reuse.
        void commit(std::size_t accepted) {
            check_live();
            if (!pending_) throw std::logic_error("No active reservation");
            if (accepted > pending_) throw std::invalid_argument("Acceptance exceeds reservation");
            committed_ += accepted;
            pending_ = 0;
            trim(pages_for(committed_));
        }

        // Safe to repeat. A released or moved-from handle cannot be reused.
        bool release() noexcept {
            if (!state_) return false;
            trim(0);
            state_.reset();
            return true;
        }

        // Includes pending pages. The view expires on mutation or destruction.
        std::span<const PageId> pages() const {
            check_live();
            return pages_;
        }
        std::size_t committed_tokens() const {
            check_live();
            return committed_;
        }
        std::size_t reserved_tokens() const {
            check_live();
            return pending_;
        }

    private:
        friend class PagePool;
        explicit Sequence(std::shared_ptr<State> state, std::span<const PageId> prefix = {})
            : state_(std::move(state)), pages_(prefix.begin(), prefix.end()),
              committed_(prefix.size() * page_tokens) {
            for (auto id : pages_) ++state_->refs[id];
        }

        static std::size_t pages_for(std::size_t tokens) noexcept {
            return tokens / page_tokens + (tokens % page_tokens != 0);
        }
        void check_live() const {
            if (!state_) throw std::logic_error("Inactive sequence");
        }
        void trim(std::size_t keep) noexcept {
            while (pages_.size() > keep) {
                const auto id = pages_.back();
                pages_.pop_back();
                if (--state_->refs[id] == 0) {
                    if (state_->observer) state_->observer->reclaimed(id);
                    state_->free.push_back(id);
                }
            }
        }

        std::shared_ptr<State> state_;
        std::vector<PageId> pages_;
        std::size_t committed_;
        std::size_t pending_ = 0;
    };

    explicit PagePool(std::size_t count, Observer* observer=nullptr)
        : state_(std::make_shared<State>(count,observer)) {}
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;
    Sequence create() const { return Sequence(state_); }
    std::size_t free_pages() const noexcept { return state_->free.size(); }
};

}  // namespace cloudsllm
