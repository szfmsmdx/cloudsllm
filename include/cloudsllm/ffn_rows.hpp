#pragma once

#include <cstdint>
#include <string_view>

namespace cloudsllm::ffn {

// Opt in only explicitly selected shapes. Small or uneven batches use all-reduce.
constexpr int row_bit(std::int64_t rows) {
    return rows == 240 ? 1 : rows == 2048 ? 2 : rows == 4096 ? 4 : 0;
}

// Encode invalid settings too, so all ranks reach the same startup check.
constexpr int parse_rows(const char* text) {
    if (!text || std::string_view(text) == "0") return 0;
    std::string_view value(text);
    int bits = 0;
    for (;;) {
        auto end = value.find(',');
        auto item = value.substr(0, end);
        int bit = item == "240" ? row_bit(240) :
                  item == "2048" ? row_bit(2048) :
                  item == "4096" ? row_bit(4096) : 0;
        if (!bit || (bits & bit)) return -1;
        bits |= bit;
        if (end == value.npos) return bits;
        value.remove_prefix(end + 1);
    }
}

}  // namespace cloudsllm::ffn
