#include "cloudsllm/wire.hpp"
#include <cassert>

using namespace cloudsllm::wire;
template<class F>
void rejects(F f) {
    try { f(); } catch (const std::logic_error&) { return; }
    assert(false);
}

int main() {
    Header h{{'C','L','M','1'},1,5,3,{2,2,0},1,0.95f};
    std::string payload(reinterpret_cast<const char*>(&h)+4,sizeof(h)-4);
    payload += "idss";
    std::array<Word,3> prompt{1,2,163839};
    payload.append(reinterpret_cast<const char*>(prompt.data()),sizeof(prompt));
    auto parse_frame = [&] {
        size_t offset = 0;
        return parse([&](void* dst,size_t count) {
            if (count>payload.size()-offset) throw std::invalid_argument("Partial request");
            std::memcpy(dst,payload.data()+offset,count);
            offset += count;
        }, h.magic);
    };
    auto request = parse_frame();
    assert(request.id=="id" && request.session=="ss" && request.parent.empty());
    assert(request.prompt[2]==163839 && request.limit==5 && request.ignore_eos);
    Output out(request);
    std::vector<Word> sent;
    auto write = [&](const void* p,size_t n) {
        auto* src = static_cast<const Word*>(p);
        sent.insert(sent.end(),src,src+n/sizeof(Word));
    };
    out.tokens(prompt,write);
    rejects([&]{ out.finish(0,false,write); });
    rejects([&]{ out.finish(0,true,write); });
    rejects([&]{ out.tokens(prompt,write); });
    out.tokens(std::array<Word,2>{4,5},write);
    rejects([&]{ out.finish(4,false,write); });
    out.finish(2,false,write);
    assert((sent==std::vector<Word>{1,3,1,2,163839,1,2,4,5,2,4,3,5,2,0}));
    rejects([&]{ out.finish(2,false,write); });
    payload.back()=char(127);
    rejects(parse_frame);
    payload.pop_back();
    rejects(parse_frame);
    h.count=max_context;
    rejects([&]{ h.validate(); });
}
