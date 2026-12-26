#include "cloudsllm/server.hpp"
#include "cloudsllm/prefix.hpp"
#include "cloudsllm/network.hpp"
#include "cloudsllm/draft.hpp"
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <iostream>
#include <list>
#include <optional>

namespace cloudsllm {
namespace {
using wire::Word;
using at::Tensor;
using Sequence = PagePool::Sequence;
constexpr int block = 5;

enum class Op : int { clear=1, clone, prefill, verify, single };
struct Command {
    Op op;
    int batch, steps, span, arg;
};
static_assert(sizeof(Command)==5*sizeof(int));

struct HostStep {
    std::vector<int> slots, lengths, pages, tokens;
    int span = 0;
    void add(int slot, const Sequence& sequence, int steps) {
        int start = sequence.committed_tokens();
        slots.push_back(slot);
        lengths.push_back(start);
        span=std::max(span,start+steps);
    }
    void table(const Sequence& s) {
        int columns=(span+63)/64;
        size_t end=pages.size()+columns;
        auto source=s.pages();
        if (source.size()>size_t(columns)) throw std::logic_error("Page table overflow");
        pages.insert(pages.end(),source.begin(),source.end());
        pages.resize(end,-1);
    }
};

struct Result {
    int keep;
    std::array<int,block> output; // accepted candidates followed by corrected token
};

// Rank zero owns the scheduler, draft and random draws. Each worker executes
// the same native forward, then commits the lengths chosen by rank zero.
class Team {
    Network& net_;
    Draft* draft_;
    Parallel& group_;
    bool lead_;
    at::TensorOptions opts_;
public:
    Team(Network& net,Draft* draft,Parallel& group)
        : net_(net),draft_(draft),group_(group),lead_(group.rank()==0),
          opts_(at::TensorOptions().device(at::kCUDA,group.rank()).dtype(at::kInt)) {
        TORCH_CHECK(lead_==(draft_!=nullptr));
    }

    std::vector<Result> call(Command cmd, const HostStep* h=nullptr) {
        auto head = lead_ ? at::from_blob(&cmd,{5},at::kInt).to(opts_) : at::empty({5},opts_);
        group_.broadcast(head);
        if (!lead_) std::memcpy(&cmd,head.cpu().const_data_ptr(),sizeof(cmd));
        if (cmd.op==Op::clear) {
            net_.clear(cmd.arg);
            if (lead_) draft_->clear(cmd.arg);
            return {};
        }
        if (cmd.op==Op::clone) {
            net_.copy_state(cmd.batch,cmd.arg);
            if (lead_) draft_->copy_state(cmd.batch,cmd.arg);
            return {};
        }
        const int b=cmd.batch,t=cmd.steps,cols=(cmd.span+63)/64;
        bool verify=cmd.op==Op::verify;
        int input=verify ? b : b*t;
        int words=b*(2+cols)+input;
        Tensor data;
        if (lead_) {
            TORCH_CHECK(h && int(h->tokens.size())==input && int(h->slots.size())==b &&
                        int(h->lengths.size())==b && int(h->pages.size())==b*cols);
            std::vector<int> m;
            m.reserve(words);
            for (auto* v : {&h->slots,&h->lengths,&h->pages,&h->tokens})
                m.insert(m.end(),v->begin(),v->end());
            data=at::from_blob(m.data(),{words},at::kInt).to(opts_);
        } else data=at::empty({words},opts_);
        group_.broadcast(data);
        auto slots=data.narrow(0,0,b),lens=data.narrow(0,b,b);
        auto pages=data.narrow(0,2*b,b*cols).view({b,cols});
        auto ids=data.narrow(0,b*(2+cols),input).to(at::kLong);
        net_.select(slots,pages,lens);
        if (lead_) draft_->select(slots);
        auto fp=opts_.dtype(at::kFloat);
        Tensor tokens,candidates,q;
        if (verify) {
            if (lead_) {
                std::tie(tokens,candidates,q)=draft_->propose(ids,at::rand({b,4},fp));
                ids=at::cat({ids.view({b,1}),tokens},1);
            } else ids=at::empty({b,t},opts_.dtype(at::kLong));
            group_.broadcast(ids);
        }
        auto [logits,taps]=net_.forward(ids.view({b,t}),cmd.span,verify,true,!verify);
        Tensor keep,output;
        if (verify) {
            if (lead_) {
                Tensor bonus;
                std::tie(keep,bonus)=verify_block(logits,tokens,candidates,q,at::rand({b,5},fp));
                output=at::cat({tokens,bonus.view({b,1})},1);
            } else keep=at::empty({b},opts_);
            group_.broadcast(keep);
            net_.commit(keep);
        } else if (lead_) {
            keep=at::full({b},t,opts_);
            if (cmd.arg) output=sample_target(logits.squeeze(1),at::rand({b},fp)).view({b,1});
        }
        if (!lead_) return {};
        draft_->append(taps,keep);
        if (!output.defined()) return {};
        auto packed=at::cat({keep.unsqueeze(1),output.to(at::kInt)},1).cpu();
        auto ptr=packed.const_data_ptr<int>();
        std::vector<Result> result(b);
        for (int i=0; i<b; ++i) {
            auto* row=ptr+i*(verify?6:2);
            auto& r=result[i];
            r.keep=verify ? row[0] : 1;
            TORCH_CHECK(r.keep>=1 && r.keep<=block);
            std::copy_n(row+1,r.keep-1,r.output.data());
            r.output[r.keep-1]=row[verify?5:1];
        }
        return result;
    }
};

struct Task {
    std::shared_ptr<Client> client;
    int slot, anchor=-1;
    size_t cached=0;
    Sequence sequence;
    Task(std::shared_ptr<Client> c,int s,Sequence seq)
        :client(std::move(c)),slot(s),cached(seq.committed_tokens()),sequence(std::move(seq)) {}
    size_t budget() const {
        auto& r=client->input;
        return (r.prompt.size()+r.limit+block+63)/64;
    }
};

uint64_t age(const Client& c) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-c.arrival).count();
}

class Scheduler {
    Team& team_;
    const Settings& cfg_;
    PagePool pool_;
    PrefixCache cache_;
    std::shared_ptr<Statistics> stats_=std::make_shared<Statistics>();
    Listener listener_;
    std::list<Task> active_;
    std::vector<int> free_;
    std::shared_ptr<Client> head_;
    size_t reserved_=0;
    int rounds_=0;
    void ensure(Task& t,int n) {
        while (!t.sequence.reserve(n)) {
            if (!cache_.evict()) throw std::logic_error("Active page budget exceeded");
            ++stats_->evictions;
        }
    }
    void remove(Task& t) {
        reserved_-=t.budget();
        free_.push_back(t.slot);
        --stats_->running;
        t.client.reset();
    }
    void admit() {
        if (free_.empty()) return;
        if (!head_) head_=listener_.take(active_.empty());
        if (!head_) return;
        if (head_->disconnected()) {
            ++stats_->cancellations;
            head_.reset();
            return;
        }
        const auto& req=head_->input;
        auto cost=(req.prompt.size()+req.limit+block+63)/64;
        if (cost>size_t(cfg_.pages)) {
            ++stats_->errors;
            head_->fail();
            head_.reset();
            return;
        }
        if (reserved_+cost>size_t(cfg_.pages)) return;
        int slot=free_.back();
        free_.pop_back();
        ++stats_->admitted;
        stats_->wait_us+=age(*head_);
        auto match=cache_.lookup(req.prompt);
        if (match) team_.call({Op::clone,match->slot,0,0,slot});
        else team_.call({Op::clear,0,0,0,slot});
        auto seq=match ? std::move(match->pages) : pool_.create();
        active_.emplace_back(std::move(head_),slot,std::move(seq));
        reserved_+=cost;
        ++stats_->running;
    }
    void emit(Task& t, const Result& result) {
        auto& c=*t.client;
        auto n=std::min<int>(result.keep,c.output.remaining());
        std::array<Word,block> tokens{};
        bool stop=false;
        for (int i=0;i<n;++i) {
            tokens[i]=result.output[i];
            if (!c.input.ignore_eos && tokens[i]==163586) {
                stop=true;
                n=i+1;
                break;
            }
        }
        t.anchor=tokens[n-1];
        try {
            c.send(std::span<const Word>(tokens.data(),n));
            if (c.output.sent()==Word(n)) {
                stats_->ttft_us+=age(c);
                ++stats_->first_tokens;
            }
            if (stop || !c.output.remaining()) {
                c.finish(t.cached,stop);
                ++stats_->completed;
                stats_->prompts+=c.input.prompt.size();
                stats_->cached+=t.cached;
                stats_->generated+=c.output.sent();
                remove(t);
            }
        } catch (const std::runtime_error&) {
            ++stats_->cancellations;
            remove(t);
        }
    }
    void prefill(Task& task) {
        auto& seq=task.sequence;
        const auto& tokens=task.client->input.prompt;
        int length=tokens.size();
        int start=seq.committed_tokens();
        int boundary=((length-1)/256)*256;
        int end=std::min(length,start+cfg_.prefill_chunk);
        if (start<boundary) end=std::min(end,boundary);
        int count=end-start;
        ensure(task,count);
        HostStep h;
        h.add(task.slot,seq,count);
        h.table(seq);
        h.tokens.assign(tokens.begin()+start,tokens.begin()+end);
        auto outputs=team_.call({Op::prefill,1,count,h.span,end==length},&h);
        seq.commit(count);
        stats_->prefill+=count;
        if (end==boundary) {
            cache_.save(std::span<const Word>(tokens).first(end),seq,[&](int snapshot) {
                team_.call({Op::clone,task.slot,0,0,snapshot});
            });
        }
        if (end==length) emit(task,outputs.at(0));
    }
    void decode(std::vector<Task*>& rows, bool verify) {
        if (rows.empty()) return;
        HostStep h;
        int t=verify ? block : 1;
        for (auto* r:rows) {
            ensure(*r,t);
            h.add(r->slot,r->sequence,t);
            h.tokens.push_back(r->anchor);
        }
        for (auto* r:rows) h.table(r->sequence);
        auto outputs=team_.call({verify?Op::verify:Op::single,int(rows.size()),t,h.span,1},&h);
        for (size_t i=0; i<rows.size(); ++i) {
            auto& r=*rows[i];
            auto& result=outputs.at(i);
            r.sequence.commit(result.keep);
            if (verify) {
                ++stats_->verify;
                ++stats_->kept[result.keep-1];
                stats_->rejected+=block-result.keep;
            }
            emit(r,result);
        }
    }
public:
    Scheduler(Team& team,const Settings& cfg)
        : team_(team),cfg_(cfg),pool_(cfg.pages),cache_(cfg.max_active,cfg.states-cfg.max_active),
          listener_(cfg.socket,stats_) {
        for (int i=cfg.max_active-1;i>=0;--i) free_.push_back(i);
    }

    void loop() {
        std::cerr<<"cloudsllm listening, active limit "<<cfg_.max_active<<"\n";
        for (;;) {
            active_.remove_if([&](Task& r){
                if (!r.client) return true;
                if (!r.client->disconnected()) return false;
                ++stats_->cancellations;
                remove(r);
                return true;
            });
            Task* pending=nullptr;
            std::vector<Task*> verify,single;
            for (auto& t : active_) {
                if (t.anchor<0) pending=&t;
                else if (t.sequence.committed_tokens()+block>wire::max_context) single.push_back(&t);
                else verify.push_back(&t);
            }
            if (!pending) {
                auto before=active_.size();
                admit();
                if (active_.size()>before) pending=&active_.back();
            }
            if (pending && (verify.empty() || rounds_>=cfg_.decode_interval)) {
                prefill(*pending);
                rounds_=0;
            } else {
                decode(verify,true);
                decode(single,false);
                rounds_=std::min(rounds_+1,cfg_.decode_interval);
            }
        }
    }
};
} // namespace

void serve(Network& net, Draft* draft, Parallel& group, const Settings& cfg) {
    c10::InferenceMode guard;
    TORCH_CHECK(cfg.max_active>=1 && cfg.max_active<=48 && cfg.states>=cfg.max_active &&
                cfg.states<=240 && cfg.prefill_chunk>0 && cfg.prefill_chunk<=16384 &&
                cfg.decode_interval>0 && cfg.pages>=1);
    Team team(net,draft,group);
    if (group.rank()==0) Scheduler(team,cfg).loop();
    else for (;;) team.call({});
}
} // namespace cloudsllm
