#pragma once

#include <algorithm>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string_view>

namespace cloudsllm {

// TP8 replicates the router inputs. Each group of four ranks computes a
// complete copy of the routing decisions for an explicitly qualified shape.
class GateRows {
    int mask_;
    explicit constexpr GateRows(int mask) : mask_(mask) {}

public:
    static constexpr int ranks = 8, parts = 4;
    struct Slice {
        int first, count;
    };

    // Return a sentinel on invalid options so every rank can participate in
    // the same startup collective before an error is reported.
    static constexpr GateRows parse(std::string_view value) {
        if (value.empty() || value == "0") return GateRows(0);
        if (value == "rows4:2048") return GateRows(1);
        if (value == "rows4:4096") return GateRows(2);
        if (value == "rows4:2048,4096") return GateRows(3);
        return GateRows(-1);
    }
    static GateRows configured() {
        static const auto mode = [] {
            auto* value = std::getenv("CLOUDSLLM_TENSOR_GATE");
            return parse(value ? value : "");
        }();
        return mode;
    }
    constexpr int code() const { return mask_; }
    bool agreed(std::span<const int> codes) const {
        return mask_ >= 0 && codes.size() == ranks &&
               std::all_of(codes.begin(), codes.end(), [this](int v) { return v == mask_; });
    }
    Slice slice(int rows, int rank) const {
        if (mask_ < 0 || rows <= 0 || rank < 0 || rank >= ranks)
            throw std::invalid_argument("Invalid FP32 router mode, row count or rank");
        if ((rows == 2048 && (mask_ & 1)) || (rows == 4096 && (mask_ & 2))) {
            int count = rows / parts;
            return {(rank % parts) * count, count};
        }
        return {0, rows};
    }
};
}  // namespace cloudsllm
