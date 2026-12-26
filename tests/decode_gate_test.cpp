#include "cloudsllm/decode_gate.hpp"

#include <array>
#include <cassert>
#include <set>
#include <string>
#include <vector>

using cloudsllm::DecodeGate;

int main() {
    for (auto text : {"", "0"}) {
        auto off = DecodeGate::parse(text);
        assert(off.code() == 0);
        assert(!off.plan(240, true).parts);
    }
    std::set<std::int64_t> codes;
    for (std::string axis : {"rows", "cols", "pad"}) {
        for (int p : {2,4,8}) {
            auto mode = axis + std::to_string(p) + ":";
            for (int n = 5; n <= 240; n += 5) {
                auto gate = DecodeGate::parse(mode + std::to_string(n));
                std::array<std::int64_t,8> witnesses;
                witnesses.fill(gate.code());
                assert(gate.agreed(witnesses));
                assert(!gate.agreed(std::span(witnesses).first(7)));
                witnesses[3] ^= 1;
                assert(!gate.agreed(witnesses));
                assert(codes.insert(gate.code()).second);
                for (int other = 1; other <= 245; ++other) {
                    assert(!gate.plan(other, false).parts);
                    if (other != n) assert(!gate.plan(other, true).parts);
                }
                auto [parts, block, columns] = gate.plan(n, true);
                if (axis == "pad" && n <= 32) {
                    assert(!parts);
                    continue;
                }
                assert(parts == p && columns == (axis == "cols"));
                if (columns) {
                    assert(896 == p*block);
                } else {
                    assert(block <= n && block*p >= n);
                    if (axis == "pad") assert(block%32 == 0);
                    else assert(block == (n+p-1)/p);
                }
                std::vector<int> gathered;
                int total = columns ? 896 : n;
                for (int rank = 0; rank < 8; ++rank) {
                    int begin = rank%p*block;
                    int valid = std::clamp(total-begin,0,block);
                    for (int i = 0; i < block; ++i)
                        gathered.push_back(i < valid ? begin+i : i-valid);
                }
                for (int i = 0; i < 8*block; i += p*block)
                    for (int j = 0; j < total; ++j) assert(gathered.at(i+j) == j);
            }
            auto gate = DecodeGate::parse(mode + "5,120,240");
            assert(gate.code() == DecodeGate::parse(mode + "240,5,120").code());
            assert(gate.plan(120,true).parts == p && gate.plan(240,true).parts == p);
            assert(!gate.plan(2048,true).parts && !gate.plan(4096,true).parts);
        }
    }
    for (auto text : {"rows4", "1", "rows2:5,", "cols8:-5", "rows8:4", "rows8:245",
                      "pad2:0240", "pad4:0", "pad8:", "cols4:2048", "cols1:240",
                      "rows2:240,240", "rows4:240, 5", "rows8:5,6", "rows2::5",
                      "rows4:240,cols8:240", "rows2:2400000000000000000000000"}) {
        auto invalid = DecodeGate::parse(text);
        std::array<std::int64_t,8> same;
        same.fill(invalid.code());
        assert(invalid.code() == -1 && !invalid.agreed(same));
    }
}
