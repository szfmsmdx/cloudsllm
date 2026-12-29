// Parser-only negative tests. Never loads a CUDA library.
#include "fi_settings.hpp"
#include <cassert>
#include <fstream>
#include <string>

using cloudsllm::fi::Settings;
static void put(const char* key, const char* value) {
    std::string name=std::string("CLOUDSLLM_FI_")+key;
    if (value) setenv(name.c_str(),value,1);
    else unsetenv(name.c_str());
}
static void reject() {
    try { Settings config; }
    catch (const std::runtime_error&) { return; }
    throw std::logic_error("expected invalid setting to fail");
}
int main(int argc,char** argv) {
    assert(argc==2);
    unsetenv("CLOUDSLLM_WIDE4");
    put("WIDE_CAP",nullptr);
    for (auto key : {"LIB","PACKAGE","PRECISION","ROUTE","REDUCTION","PDL","CAP","ARENA_MIB","TACTICS"})
        put(key,nullptr);
    const auto cwd=std::filesystem::current_path();
    reject();
    put("LIB",cwd.c_str());
    put("PACKAGE",cwd.c_str());
    reject();
    put("PRECISION","mxfp8");
    reject();
    put("ROUTE","packed");
    reject();
    put("REDUCTION","fp32");
    Settings base;
    assert(base.precision==1 && base.route==2 && base.deferred==1 && base.pdl==0);
    put("PRECISION","auto");
    reject();
    put("PRECISION","front");
    put("ARENA_MIB","2048abc");
    reject();
    put("ARENA_MIB","1024");
    put("CAP","239");
    reject();
    put("CAP","4096");
    put("PDL","-1");
    reject();
    put("PDL","0");
    put("TACTICS",argv[1]);
    for (auto text : {"", "fi072 1 2 1 0\n5 8 123", "fi072 2 2 1 0\n5 8 1\n5 16 2",
                       "fi072 2 2 1 0\n5 8", "fi072 2 2 1 0\n8192 8 1", "fi072 2 2 1 0\n5 8 -1"}) {
        std::ofstream file(argv[1]);
        file<<text;
        file.close();
        reject();
    }
    std::ofstream(argv[1])<<"fi072 2 2 1 0\n5 8 123\n240 16 88\n";
    Settings front;
    assert(front.precision==2 && front.tactics.at(240).second==88);
    std::filesystem::remove(argv[1]);
    put("TACTICS",nullptr);
    put("PRECISION","bf16");
    put("ROUTE","fp32");
    put("REDUCTION","bf16");
    Settings bf;
    assert(bf.precision==0 && bf.route==1 && !bf.deferred);
    put("PRECISION","k31");
    reject();
    put("ROUTE","k31");
    reject();
    put("REDUCTION","k31");
    Settings reference;
    assert(reference.activation()==2 && reference.routing(64)==2 && reference.routing(65)==1);
    assert(reference.finalize(73)==1 && reference.finalize(74)==0 && reference.finalize(2048)==0);
    assert(!reference.wide_capacity && reference.capacity==4096);
    put("ARENA_MIB",nullptr);
    setenv("CLOUDSLLM_WIDE4","1",1);
    Settings wide;
    assert(wide.wide_capacity==16384 && wide.capacity==4096 && wide.arena_mib==5120);
    assert(wide.routing(16384)==1 && !wide.finalize(16384));
    put("WIDE_CAP","8192");
    assert(Settings().wide_capacity==8192 && Settings().arena_mib==3072);
    put("WIDE_CAP","4096");
    assert(Settings().wide_capacity==4096 && Settings().arena_mib==2048);
    put("WIDE_CAP","12288");
    reject();
    unsetenv("CLOUDSLLM_WIDE4");
    assert(Settings().wide_capacity==0);
}
