#pragma once

#include "cloudsllm/kda.hpp"

#include <cstdlib>
#include <string_view>

namespace cloudsllm::kda {

// The first tuning targets are single-sequence full chunks and a full
// verification batch. Shorter shapes continue through the existing kernels.
constexpr bool prefill_shape(int batch, int steps, int heads) {
    return batch == 1 && (steps == 2048 || steps == 4096) && heads == local_heads;
}
constexpr bool verify_shape(int batch, int steps, int heads) {
    return batch == 48 && steps == verify_width && heads == local_heads;
}

struct Options {
    int mask;
    static constexpr Options parse(std::string_view text) {
        if (text.empty() || text == "0") return {0};
        int bits = 0;
        while (true) {
            auto pos = text.find(',');
            auto name = text.substr(0, pos);
            int bit = name == "prefill" ? 1 : name == "verify" ? 2 : name == "commit" ? 4 : 0;
            if (!bit || (bits & bit)) return {-1};
            bits |= bit;
            if (pos == std::string_view::npos) return {bits};
            text.remove_prefix(pos + 1);
        }
    }
    static Options configured() {
        static const auto opts = [] {
            const char* text = std::getenv("CLOUDSLLM_KDA_OPT");
            return parse(text ? text : "");
        }();
        return opts;
    }
    constexpr bool prefill(bool chunked, bool pending, int batch, int steps, int heads) const {
        return mask > 0 && (mask & 1) && chunked && !pending && prefill_shape(batch, steps, heads);
    }
    constexpr bool verify(bool pending, int batch, int steps, int heads) const {
        return mask > 0 && (mask & 2) && pending && verify_shape(batch, steps, heads);
    }
    constexpr bool commit(int batch, int steps, int heads) const {
        return mask > 0 && (mask & 4) && verify_shape(batch, steps, heads);
    }
};

}  // namespace cloudsllm::kda
