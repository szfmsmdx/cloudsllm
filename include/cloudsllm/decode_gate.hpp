#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string_view>

namespace cloudsllm {

// A separate whitelist for width-five verification. No prefills, including
// short final chunks, may use shapes authorized here. One axis/partition
// count per run and one bit per possible batch size in [1,48].
class DecodeGate {
    using Code = std::int64_t;
    static constexpr int shift = 48;
    Code value_;
    explicit constexpr DecodeGate(Code value) : value_(value) {}
    static constexpr Code bit(int rows) {
        return rows > 0 && rows <= 240 && rows%5 == 0 ? Code(1) << (rows/5-1) : 0;
    }

public:
    struct Plan {
        int parts = 0;
        int block = 0;
        bool columns = false;
    };
    static constexpr DecodeGate parse(std::string_view value) {
        if (value.empty() || value == "0") return DecodeGate(0);
        int tag = value.starts_with("rows") ? 0 : value.starts_with("cols") ? 1 :
                  value.starts_with("pad") ? 2 : -1;
        if (tag < 0) return DecodeGate(-1);
        value.remove_prefix(tag == 2 ? 3 : 4);
        if (value.size() < 3 || value[1] != ':' ||
            (value[0] != '2' && value[0] != '4' && value[0] != '8'))
            return DecodeGate(-1);
        Code code = Code(16*tag + value[0]-'0') << shift;
        value.remove_prefix(2);
        for (;;) {
            if (value.empty() || value.front() == '0') return DecodeGate(-1);
            int n = 0;
            while (!value.empty() && value.front() != ',') {
                if (value.front() < '0' || value.front() > '9') return DecodeGate(-1);
                n = 10*n + value.front()-'0';
                if (n > 240) return DecodeGate(-1);
                value.remove_prefix(1);
            }
            if (!bit(n) || (code & bit(n))) return DecodeGate(-1);
            code |= bit(n);
            if (value.empty()) return DecodeGate(code);
            value.remove_prefix(1);
        }
    }
    static DecodeGate configured() {
        static const auto selection = [] {
            const char* value = std::getenv("CLOUDSLLM_DECODE_GATE");
            return parse(value ? value : "");
        }();
        return selection;
    }
    constexpr Code code() const { return value_; }
    bool agreed(std::span<const Code> codes) const {
        return value_ >= 0 && codes.size() == 8 &&
               std::all_of(codes.begin(), codes.end(), [this](Code v) { return v == value_; });
    }
    constexpr Plan plan(int rows, bool verify_five) const {
        if (!verify_five || value_ <= 0 || !(bit(rows) & value_)) return {};
        int mode = int(value_ >> shift);
        int parts = mode & 15;
        if (mode/16 == 1) return {parts,896/parts,true};
        int block = (rows+parts-1)/parts;
        if (mode/16 == 2) block = ((block+31)/32)*32;
        if (block >= rows) return {};
        return {parts,block,false};
    }
};

}  // namespace cloudsllm
