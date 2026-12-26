#pragma once

#include <string_view>

namespace cloudsllm {

// Local row count, after DP8 padding. No target span buckets or page tables.
struct DraftGraphRows {
    int mask;
    static constexpr int warmups = 7;
    static constexpr DraftGraphRows parse(std::string_view value) {
        if (value.empty() || value == "0") return {0};
        if (value == "5") return {1};
        if (value == "6") return {2};
        if (value == "5,6") return {3};
        return {-1};
    }
    constexpr bool accepts(int rows) const {
        return mask > 0 && ((rows == 5 && (mask & 1)) || (rows == 6 && (mask & 2)));
    }
    constexpr bool valid(bool distributed, int full_graphs) const {
        return mask == 0 || (mask > 0 && distributed && full_graphs == 0);
    }
};

}  // namespace cloudsllm
