#pragma once
#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cloudsllm::fi {
struct Settings {
    std::filesystem::path libraries, package;
    int precision = -1, route = -1, deferred = -1;
    int pdl = 0, capacity = 4096, arena_mib = 2048, wide_capacity = 0;
    std::map<int,std::pair<int,int>> tactics;

    static std::string required(const char* name) {
        auto* value = std::getenv(name);
        if (!value || !*value) throw std::runtime_error(std::string("Missing ") + name);
        return value;
    }
    static int choice(const char* name, std::initializer_list<std::string_view> choices) {
        const auto input = required(name);
        int i = 0;
        for (auto allowed : choices) {
            if (input == allowed) return i;
            ++i;
        }
        throw std::runtime_error(std::string("Invalid ") + name + "=" + input);
    }
    static int integer(const char* name, int fallback, int low, int high) {
        if (!std::getenv(name)) return fallback;
        auto input = required(name);
        int value = 0;
        auto end = input.data() + input.size();
        auto parsed = std::from_chars(input.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value < low || value > high)
            throw std::runtime_error(std::string("Invalid ") + name + "=" + input);
        return value;
    }
    bool k31() const { return precision==3; }
    int activation() const { return k31() ? 2 : precision; }
    int routing(int64_t n) const { return k31() ? (n<=64 ? 2 : 1) : route; }
    int finalize(int64_t n) const { return k31() ? int(n*3584*2 <= 512*1024) : deferred; }
    Settings() {
        libraries = required("CLOUDSLLM_FI_LIB");
        package = required("CLOUDSLLM_FI_PACKAGE");
        if (!libraries.is_absolute() || !package.is_absolute() ||
            !std::filesystem::is_directory(libraries) || !std::filesystem::is_directory(package))
            throw std::runtime_error("FI needs absolute library and package directories");
        precision = choice("CLOUDSLLM_FI_PRECISION", {"bf16","mxfp8","front","k31"});
        route = choice("CLOUDSLLM_FI_ROUTE", {"bf16","fp32","packed","k31"});
        deferred = choice("CLOUDSLLM_FI_REDUCTION", {"bf16","fp32","k31"});
        if (k31() != (route==3) || k31() != (deferred==2))
            throw std::runtime_error("k31 activation, routing and local reduction must be selected together");
        pdl = integer("CLOUDSLLM_FI_PDL",0,0,1);
        capacity = integer("CLOUDSLLM_FI_CAP",4096,240,8192);
        if (auto* v=std::getenv("CLOUDSLLM_WIDE4"); v && std::string_view(v)=="1" && k31()) {
            wide_capacity = integer("CLOUDSLLM_FI_WIDE_CAP",16384,4096,16384);
            if (wide_capacity!=4096 && wide_capacity!=8192 && wide_capacity!=16384)
                throw std::runtime_error("CLOUDSLLM_FI_WIDE_CAP expects 4096, 8192 or 16384");
        }
        // The provider's temporary storage is shared by all layers and calls.
        const int default_mib=wide_capacity==16384 ? 5120 : wide_capacity==8192 ? 3072 : 2048;
        arena_mib = integer("CLOUDSLLM_FI_ARENA_MIB",default_mib,128,8192);
        if (std::getenv("CLOUDSLLM_FI_TACTICS")) {
            std::ifstream input(required("CLOUDSLLM_FI_TACTICS"));
            std::string tag;
            int a, r, d, p;
            if (!(input >> tag >> a >> r >> d >> p) || tag != "fi072" ||
                a != precision || r != route || d != deferred || p != pdl)
                throw std::runtime_error("Cannot read matching FI tactic profile");
            while (input >> std::ws && !input.eof()) {
                int n, tile, tactic;
                if (!(input >> n >> tile >> tactic) || n < 1 ||
                    (n > capacity && !((n==4096 || n==8192 || n==16384) && n<=wide_capacity)) ||
                    tile < 1 || tactic < 0 || !tactics.emplace(n,std::pair{tile,tactic}).second)
                    throw std::runtime_error("Malformed FI tactic row");
            }
            if (!input.eof() || tactics.empty()) throw std::runtime_error("Incomplete FI tactic profile");
        }
    }
};
} // namespace cloudsllm::fi
