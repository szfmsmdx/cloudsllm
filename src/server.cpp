#include "cloudsllm/server.hpp"
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace cloudsllm {
namespace {
struct Fd {
    int fd;
    explicit Fd(int x): fd(x) {}
    ~Fd() { if (fd>=0) ::close(fd); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
};

void receive(int fd, void* dest, size_t len) {
    auto* ptr = static_cast<char*>(dest);
    while (len) {
        auto n=::recv(fd,ptr,len,0);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) throw std::runtime_error("Short read");
        ptr+=n; len-=n;
    }
}
void transmit(int fd, const void* data, size_t len) {
    auto* ptr = static_cast<const char*>(data);
    while (len) {
        auto n=::send(fd,ptr,len,MSG_NOSIGNAL);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) throw std::runtime_error("Short write");
        ptr+=n; len-=n;
    }
}
void failure(int fd) noexcept {
    constexpr wire::Word error[] = {3,0};
    ::send(fd,error,sizeof(error),MSG_NOSIGNAL | MSG_DONTWAIT);
}
}

std::string Statistics::prometheus() const {
    std::ostringstream s;
    auto metric = [&](const char* name, auto value) {
        s<<"cloudsllm:"<<name<<" "<<value<<"\n";
    };
    metric("requests_total",arrivals.load());
    metric("protocol_failures_total",protocol_errors.load());
    metric("metrics_failures_total",metrics_errors.load());
    metric("num_queue_reqs",queued.load());
    metric("num_running_reqs",running.load());
    metric("completed_total",completed.load());
    metric("failures_total",errors.load());
    metric("cancelled_total",cancellations.load());
    metric("prompt_tokens_total",prompts.load());
    metric("cached_tokens_total",cached.load());
    metric("generation_tokens_total",generated.load());
    metric("prefill_tokens_total",prefill.load());
    metric("verify_rows_total",verify.load());
    metric("rejected_drafts_total",rejected.load());
    metric("queue_time_seconds_sum",wait_us.load()/1e6);
    metric("queue_time_seconds_count",admitted.load());
    metric("ttft_seconds_sum",ttft_us.load()/1e6);
    metric("ttft_seconds_count",first_tokens.load());
    metric("evictions_total",evictions.load());
    metric("host_pages_written_total",host_writes.load());
    metric("host_pages_read_total",host_reads.load());
    metric("host_io_seconds_total",host_io_us.load()/1e6);
    metric("host_checkpoints_saved_total",checkpoint_saves.load());
    metric("host_checkpoints_loaded_total",checkpoint_loads.load());
    metric("host_checkpoint_io_seconds_total",checkpoint_io_us.load()/1e6);
    metric("snapshot_count",snapshot_count.load());
    metric("snapshot_evictions_total",snapshot_evictions.load());
    metric("prefill_passes_total",prefill_passes.load());
    metric("prefill_rows_total",prefill_requests.load());
    metric("decode_passes_total",decode_passes.load());
    metric("decode_seconds_total",decode_time_us.load()/1e6);
    metric("prefill_seconds_total",prefill_time_us.load()/1e6);
    for (int i=0;i<5;++i)
        s<<"cloudsllm:verified_blocks_total{materialized=\""<<i+1<<"\"} "<<kept[i].load()<<"\n";
    return s.str();
}
Client::Client(int fd, wire::Request req, Clock::time_point arrived)
    : input(std::move(req)), output(input), arrival(arrived), fd_(fd) {}
Client::~Client() { ::close(fd_); }
bool Client::disconnected() const {
    pollfd p{fd_,POLLIN | POLLRDHUP,0};
    return poll(&p,1,0)>0 && (p.revents & (POLLERR|POLLHUP|POLLRDHUP|POLLNVAL));
}
void Client::send(std::span<const wire::Word> tokens) {
    output.tokens(tokens,[&](const void* p,size_t n){ transmit(fd_,p,n); });
}
void Client::finish(wire::Word cached, bool stop) {
    output.finish(cached,stop,[&](const void* p,size_t n){ transmit(fd_,p,n); });
}
void Client::fail() noexcept { failure(fd_); }

struct Listener::Impl {
    Fd listener;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::shared_ptr<Client>> queue;
    std::shared_ptr<Statistics> stats;
    std::string path;
    std::array<std::jthread,4> readers;

    Impl(const std::string& endpoint, std::shared_ptr<Statistics> s)
        : listener(::socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0)),stats(std::move(s)),path(endpoint) {
        sockaddr_un addr{};
        addr.sun_family=AF_UNIX;
        if (path.empty() || path.size()>=sizeof(addr.sun_path) || path.find('\0')!=std::string::npos)
            throw std::invalid_argument("Invalid socket path");
        std::memcpy(addr.sun_path,path.c_str(),path.size()+1);
        if (::bind(listener.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))!=0)
            throw std::runtime_error("Cannot bind a fresh Unix socket");
        if (chmod(path.c_str(),0600)!=0 || ::listen(listener.fd,256)!=0) {
            ::unlink(path.c_str());
            throw std::runtime_error("Cannot listen on private Unix socket");
        }
        for (auto& t : readers) t=std::jthread([this](std::stop_token stop){ loop(stop); });
    }
    ~Impl() {
        for (auto& t: readers) t.request_stop();
        shutdown(listener.fd,SHUT_RDWR);
        for (auto& t: readers) t.join();
        ::unlink(path.c_str());
    }
    void loop(std::stop_token stop) {
        while (!stop.stop_requested()) {
            Fd c(::accept4(listener.fd,nullptr,nullptr,SOCK_CLOEXEC));
            if (c.fd < 0) {
                if (errno!=EINTR) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            auto start = Clock::now();
            timeval in{10,0}, out{0,250000};
            setsockopt(c.fd,SOL_SOCKET,SO_RCVTIMEO,&in,sizeof(in));
            setsockopt(c.fd,SOL_SOCKET,SO_SNDTIMEO,&out,sizeof(out));
            bool metrics=false;
            try {
                auto read=[&](void* p,size_t n){receive(c.fd,p,n);};
                std::array<char,4> tag{};
                read(tag.data(),4);
                if (std::string_view(tag.data(),4)=="MET1") {
                    metrics=true;
                    std::string text=stats->prometheus();
                    wire::Word frame[]={4,static_cast<wire::Word>(text.size())};
                    transmit(c.fd,frame,sizeof(frame));
                    transmit(c.fd,text.data(),text.size());
                    continue;
                }
                auto request = wire::parse(read,tag);
                std::lock_guard lock(mutex);
                if (queue.size()>=512) throw std::runtime_error("Queue full");
                auto client = std::make_shared<Client>(c.fd,std::move(request),start);
                c.fd=-1;
                queue.emplace_back(std::move(client));
                queue.back()->sequence=++stats->arrivals;
                queue.back()->enqueued=Clock::now();
                ++stats->queued;
                ready.notify_one();
            } catch (const std::exception&) {
                if (metrics) ++stats->metrics_errors;
                else ++stats->protocol_errors;
                if (c.fd>=0) failure(c.fd);
            }
        }
    }
};

Listener::Listener(const std::string& path, std::shared_ptr<Statistics> stats)
    : impl_(std::make_unique<Impl>(path,std::move(stats))) {}
Listener::~Listener() = default;
std::shared_ptr<Client> Listener::take(bool block) {
    auto& m=*impl_;
    std::unique_lock lock(m.mutex);
    if (block) m.ready.wait(lock,[&]{ return !m.queue.empty(); });
    if (m.queue.empty()) return {};
    auto client=std::move(m.queue.front());
    m.queue.pop_front();
    // The scheduler decrements queued when actual processing starts.
    return client;
}
} // namespace cloudsllm
