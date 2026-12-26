#include "cloudsllm/kda_opt.hpp"

#include <array>
#include <cassert>
#include <string_view>

using namespace cloudsllm::kda;

int main() {
    static_assert(Options::parse("").mask == 0 && Options::parse("0").mask == 0);
    static_assert(Options::parse("commit,verify,prefill").mask == 7);
    for (auto bad : {"1", "all", "0,prefill", "verify,", ",commit", "prefill,,verify",
                     "commit,commit", "prefill, verify", "VERIFY", "prefill,other"}) {
        auto opt = Options::parse(bad);
        assert(opt.mask == -1);
        assert(!opt.prefill(true, false, 1, 4096, 12));
        assert(!opt.verify(true, 48, 5, 12) && !opt.commit(48, 5, 12));
    }
    constexpr std::array<std::string_view, 8> names = {
        "0", "prefill", "verify", "prefill,verify", "commit", "prefill,commit",
        "verify,commit", "prefill,verify,commit"};
    for (int mask = 0; mask < 8; ++mask) {
        auto opt = Options::parse(names[mask]);
        assert(opt.mask == mask);
        for (int b = 1; b <= 48; ++b) {
            for (int t : {1, 4, 5, 6, 64, 1024, 2047, 2048, 2049, 4095, 4096, 4097, 8192}) {
                for (int h : {8, 12, 96}) {
                    const bool long_shape = b == 1 && (t == 2048 || t == 4096) && h == 12;
                    const bool short_shape = b == 48 && t == 5 && h == 12;
                    assert(opt.prefill(true, false, b, t, h) == (long_shape && (mask & 1)));
                    assert(!opt.prefill(false, false, b, t, h));
                    assert(!opt.prefill(true, true, b, t, h));
                    assert(opt.verify(true, b, t, h) == (short_shape && (mask & 2)));
                    assert(!opt.verify(false, b, t, h));
                    assert(opt.commit(b, t, h) == (short_shape && (mask & 4)));
                }
            }
        }
    }
}
