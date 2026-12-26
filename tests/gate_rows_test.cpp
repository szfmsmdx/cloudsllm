#include "cloudsllm/gate_rows.hpp"

#include <array>
#include <cassert>
#include <vector>

using cloudsllm::GateRows;

int main() {
    for (auto value : {"", "0", "rows4:2048", "rows4:4096", "rows4:2048,4096"}) {
        auto plan = GateRows::parse(value);
        std::array<int, 8> codes;
        codes.fill(plan.code());
        assert(plan.agreed(codes));
        assert(!plan.agreed(std::span(codes).first(7)));
        codes[7] ^= 1;
        assert(!plan.agreed(codes));
        for (int n = 1; n <= 16384; ++n) {
            const bool split =
                (n == 2048 && std::string_view(value).find("2048") != std::string_view::npos) ||
                (n == 4096 && std::string_view(value).find("4096") != std::string_view::npos);
            for (int rank = 0; rank < 8; ++rank) {
                auto [start, count] = plan.slice(n, rank);
                assert(count == (split ? n/4 : n));
                assert(start == (split ? (rank%4)*count : 0));
                assert(start + count <= n);
            }
        }
    }

    auto plan = GateRows::parse("rows4:2048,4096");
    for (int n : {2048, 4096}) {
        // Mirror the row order of NCCL AllGather followed by narrow(0,0,n).
        std::vector<int> gathered;
        for (int rank = 0; rank < 8; ++rank) {
            auto [start, count] = plan.slice(n, rank);
            for (int i = 0; i < count; ++i) gathered.push_back(start + i);
        }
        assert(int(gathered.size()) == 2*n);
        for (int i = 0; i < n; ++i) assert(gathered[i] == i && gathered[i+n] == i);
    }
    for (int id = 0; id < 896; ++id) assert(int(float(id)) == id);
    for (auto text : {"1", "rows8:2048", "rows2:4096", "rows4:1024", "rows4:512",
                      "rows4:2048,1536", "rows4:2048,4096,", "rows4:2048,2048", "rows4:8192"}) {
        auto bad = GateRows::parse(text);
        std::array<int, 8> codes;
        codes.fill(bad.code());
        assert(!bad.agreed(codes));
        bool threw = false;
        try { bad.slice(2048, 0); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }
}
