#include "cloudsllm/draft_graph.hpp"

#include <array>
#include <cassert>
#include <string_view>

using cloudsllm::DraftGraphRows;

int main() {
    static_assert(DraftGraphRows::parse("").mask == 0);
    static_assert(DraftGraphRows::warmups == 7);
    constexpr std::array<std::string_view, 4> modes = {"0", "5", "6", "5,6"};
    for (int mask = 0; mask < 4; ++mask) {
        auto plan = DraftGraphRows::parse(modes[mask]);
        assert(plan.mask == mask);
        for (int graphs : {0, 1, 32}) {
            assert(plan.valid(false, graphs) == (mask == 0));
            assert(plan.valid(true, graphs) == (mask == 0 || graphs == 0));
        }
        for (int b = 1; b <= 48; ++b) {
            int n = (b + 7) / 8;
            assert(plan.accepts(n) == ((b >= 33 && b <= 40 && (mask & 1)) ||
                                       (b >= 41 && (mask & 2))));
            // Mask out the padded suffix after local proposal. Even when a
            // shard wraps, it cannot read a physical row twice.
            for (int rank = 0; rank < 8; ++rank) {
                std::array<bool, 48> seen{};
                for (int i = 0; i < n; ++i) {
                    int logical = rank * n + i;
                    int actual = (rank * n % b + i) % b;
                    assert(!seen[actual]);
                    seen[actual] = true;
                    if (logical < b) assert(actual == logical);
                }
            }
        }
    }
    for (auto text : {"1", "4", "7", "48", "6,5", "5,5", "5,6,", "5, 6", "05"}) {
        auto plan = DraftGraphRows::parse(text);
        assert(!plan.valid(true, 0));
        for (int n = 1; n <= 6; ++n) assert(!plan.accepts(n));
    }
}
