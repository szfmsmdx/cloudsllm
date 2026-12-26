#include "cloudsllm/page_pool.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
using cloudsllm::PagePool;

// Keep checks active in release builds, including calls that change state.
#define CHECK(condition)                                        \
    do {                                                        \
        if (!(condition)) throw std::runtime_error(#condition); \
    } while (false)

template <class Error, class F>
void expect_error(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected exception");
}

void speculative_boundary() {
    PagePool pool(3);
    auto seq = pool.create();
    CHECK(seq.reserve(63));
    seq.commit(63);
    const auto first = seq.pages()[0];

    CHECK(seq.reserve(5));
    CHECK(seq.committed_tokens() == 63 && seq.reserved_tokens() == 5);
    CHECK(seq.pages().size() == 2 && pool.free_pages() == 1);
    seq.commit(1);
    CHECK(seq.committed_tokens() == 64 && seq.reserved_tokens() == 0);
    CHECK(seq.pages().size() == 1 && seq.pages()[0] == first);
    CHECK(pool.free_pages() == 2);

    CHECK(seq.reserve(65));
    seq.commit(0);
    CHECK(seq.committed_tokens() == 64 && pool.free_pages() == 2);
    CHECK(seq.reserve(65));
    seq.commit(2);
    CHECK(seq.committed_tokens() == 66 && pool.free_pages() == 1);
    CHECK(seq.reserve(62));
    seq.commit(0);
    CHECK(seq.committed_tokens() == 66 && pool.free_pages() == 1);
}

void all_draft_offsets() {
    PagePool pool(3);
    for (std::size_t offset = 0; offset < 64; ++offset) {
        for (std::size_t keep = 0; keep <= 5; ++keep) {
            auto seq = pool.create();
            const auto before = 64 + offset;
            CHECK(seq.reserve(before));
            seq.commit(before);
            CHECK(seq.reserve(5));
            auto prefix = seq.share_prefix(64);
            seq.commit(keep);
            CHECK(seq.committed_tokens() == before + keep);
            CHECK(seq.pages().size() == (before + keep + 63) / 64);
            CHECK(seq.pages()[0] == prefix.pages()[0]);
            CHECK(pool.free_pages() + seq.pages().size() == 3);
            CHECK(seq.release() && pool.free_pages() == 2);
        }
    }
    CHECK(pool.free_pages() == 3);
}

void share_only_committed_whole_pages() {
    PagePool pool(4);
    auto parent = pool.create();
    CHECK(parent.reserve(129));
    parent.commit(129);
    expect_error<std::invalid_argument>([&] { parent.share_prefix(129); });
    expect_error<std::invalid_argument>([&] { parent.share_prefix(192); });
    auto child = parent.share_prefix(128);
    auto sibling = child.share_prefix(64);
    CHECK(child.committed_tokens() == 128 && child.pages().size() == 2);
    CHECK(parent.pages()[0] == sibling.pages()[0]);
    CHECK(parent.pages()[1] == child.pages()[1]);
    CHECK(pool.free_pages() == 1);
    CHECK(child.reserve(5));
    CHECK(child.pages()[2] != parent.pages()[2]);
    child.commit(3);
    CHECK(parent.committed_tokens() == 129);
    CHECK(pool.free_pages() == 0);
    CHECK(parent.release() && !parent.release());
    CHECK(pool.free_pages() == 1);
    CHECK(child.release() && pool.free_pages() == 3);
    CHECK(sibling.release() && pool.free_pages() == 4);
}

void exhaustion_is_atomic() {
    PagePool pool(2);
    auto seq = pool.create();
    CHECK(seq.reserve(60));
    seq.commit(60);
    const auto first = seq.pages()[0];
    CHECK(!seq.reserve(69));
    CHECK(!seq.reserve(std::numeric_limits<std::size_t>::max()));
    CHECK(seq.committed_tokens() == 60 && seq.reserved_tokens() == 0);
    CHECK(seq.pages().size() == 1 && seq.pages()[0] == first && pool.free_pages() == 1);
    {
        auto other = pool.create();
        CHECK(other.reserve(64));
        CHECK(!seq.reserve(5));
        CHECK(seq.reserve(4));  // Fits in the existing tail despite an empty pool.
        seq.commit(4);
    }  // Drop an unfinished reservation.
    CHECK(pool.free_pages() == 1);
    CHECK(seq.reserve(64));
    seq.commit(64);
    CHECK(pool.free_pages() == 0);
}

void invalid_transitions() {
    PagePool pool(2);
    auto seq = pool.create();
    expect_error<std::logic_error>([&] { seq.commit(0); });
    expect_error<std::invalid_argument>([&] { (void)seq.reserve(0); });
    CHECK(seq.reserve(65));
    expect_error<std::logic_error>([&] { (void)seq.reserve(1); });
    expect_error<std::invalid_argument>([&] { seq.commit(66); });
    expect_error<std::invalid_argument>([&] { seq.share_prefix(64); });
    CHECK(seq.reserved_tokens() == 65 && pool.free_pages() == 0);
    seq.commit(64);
    CHECK(seq.release() && !seq.release());
    expect_error<std::logic_error>([&] { (void)seq.reserve(1); });
    expect_error<std::logic_error>([&] { seq.commit(0); });
    expect_error<std::logic_error>([&] { seq.share_prefix(0); });
    CHECK(pool.free_pages() == 2);
}

void unique_ownership() {
    static_assert(!std::is_copy_constructible_v<PagePool::Sequence>);
    auto seq = PagePool(2).create();  // Sequence keeps its backing store alive.
    CHECK(seq.reserve(64));
    seq.commit(64);
    auto moved = std::move(seq);
    CHECK(!seq.release());
    CHECK(moved.reserve(1));
    moved.commit(1);
    CHECK(moved.committed_tokens() == 65);

    PagePool pool(1);
    auto other = pool.create();
    CHECK(other.reserve(64));
    other = std::move(moved);
    CHECK(pool.free_pages() == 1 && other.committed_tokens() == 65);
}
}  // namespace

int main() {
    speculative_boundary();
    all_draft_offsets();
    share_only_committed_whole_pages();
    exhaustion_is_atomic();
    invalid_transitions();
    unique_ownership();
}
