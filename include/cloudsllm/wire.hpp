#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cloudsllm::wire {
static_assert(std::endian::native == std::endian::little && sizeof(float)==4);
using Word = std::uint32_t;
inline constexpr Word max_context = 1u << 20;
inline constexpr Word vocabulary = 163840;

struct Header {
    std::array<char,4> magic;
    Word flags, limit, count;
    std::array<Word,3> sizes;
    float temperature, top_p;
    void validate() const {
        if (std::string_view(magic.data(),4)!="CLM1" || flags > 1 || !limit || !count ||
            limit > max_context || count > max_context-limit ||
            temperature != 1.f || top_p != 0.95f ||
            *std::max_element(sizes.begin(),sizes.end()) > 4096)
            throw std::invalid_argument("Invalid request settings");
    }
};
static_assert(sizeof(Header)==36);

struct Request {
    std::string id, session, parent;
    std::vector<Word> prompt;
    Word limit;
    bool ignore_eos;
};

// read must deliver all bytes or throw. Each connection carries one request.
template<class Read>
Request parse(Read read, const std::array<char,4>& magic) {
    Header h{};
    h.magic = magic;
    read(reinterpret_cast<char*>(&h)+4,sizeof(h)-4);
    h.validate();
    Request r;
    auto text = [&](std::string& field, Word size) {
        field.resize(size);
        if (size) read(field.data(),size);
    };
    text(r.id,h.sizes[0]); text(r.session,h.sizes[1]); text(r.parent,h.sizes[2]);
    r.limit = h.limit;
    r.ignore_eos = h.flags & 1;
    r.prompt.resize(h.count);
    read(r.prompt.data(),h.count*sizeof(Word));
    if (*std::max_element(r.prompt.begin(),r.prompt.end()) >= vocabulary)
        throw std::invalid_argument("Token outside Kimi vocabulary");
    return r;
}

class Output {
public:
    explicit Output(const Request& request)
        : limit_(request.limit), input_(request.prompt.size()), ignore_eos_(request.ignore_eos) {}
    Word sent() const { return sent_; }
    Word remaining() const { return limit_-sent_; }
    template<class Write>
    void tokens(std::span<const Word> ids, Write write) {
        if (closed_ || ids.empty() || ids.size()>4096 || ids.size()>remaining() ||
            *std::max_element(ids.begin(),ids.end()) >= vocabulary)
            throw std::logic_error("Illegal token frame");
        std::array<Word,2> h{1,static_cast<Word>(ids.size())};
        write(h.data(),sizeof(h));
        write(ids.data(),ids.size_bytes());
        sent_ += ids.size();
    }
    template<class Write>
    void finish(Word cached, bool stop, Write write) {
        if (closed_ || !sent_ || cached>input_ || (stop && ignore_eos_) || (!stop && remaining()))
            throw std::logic_error("Incomplete response");
        std::array<Word,6> frame{2,4,input_,sent_,cached,static_cast<Word>(stop)};
        write(frame.data(),sizeof(frame));
        closed_ = true;
    }
private:
    Word limit_, input_, sent_=0;
    bool ignore_eos_, closed_=false;
};
} // namespace cloudsllm::wire
