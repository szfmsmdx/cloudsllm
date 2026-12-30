#include "cloudsllm/server.hpp"
#include "cloudsllm/prefix.hpp"
#include "cloudsllm/residency.hpp"
#include "cloudsllm/checkpoint.hpp"
#include "cloudsllm/schedule.hpp"
#include "cloudsllm/network.hpp"
#include "cloudsllm/draft.hpp"
#include "cloudsllm/verify.hpp"
#include "cloudsllm/timing.hpp"
#include <numeric>
#include <cstdlib>
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAStream.h>
#include <iostream>
#include <list>
#include <optional>
#include <sstream>

namespace cloudsllm {
namespace {
using wire::Word;
using at::Tensor;
using Sequence = PagePool::Sequence;
constexpr int block = 5;

enum class Op : int { clear=1, clone, prefill, verify, single, evict, restore };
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
    void table(const Sequence& s,const Residency& storage) {
        int columns=(span+63)/64;
        size_t end=pages.size()+columns;
        auto source=s.pages();
        if (source.size()>size_t(columns)) throw std::logic_error("Page table overflow");
        if (storage.enabled()) {
            for (auto id:source) pages.push_back(storage.frame(id));
        } else pages.insert(pages.end(),source.begin(),source.end());
        pages.resize(end,-1);
    }
};

struct Result {
    int keep;
    std::array<int,block> output; // accepted candidates followed by corrected token
};

// Rank zero owns scheduling and random draws. The draft runs on rank zero
// or follows the DP8 split. Every rank commits identical target lengths.
class Team {
    Network& net_;
    Draft* draft_;
    Parallel& group_;
    bool lead_;
    at::TensorOptions opts_;
    Verify verifier_;
    Checkpoints checkpoints_;
    int states_;
    timing::Meter timer_;
    Statistics* stats_=nullptr;
public:
    Team(Network& net,Draft* draft,Parallel& group,const Settings& cfg)
        : net_(net),draft_(draft),group_(group),lead_(group.rank()==0),
          opts_(at::TensorOptions().device(at::kCUDA,group.rank()).dtype(at::kInt)),
          verifier_(net,draft,group,cfg.distributed,cfg.graphs),
          checkpoints_(net,draft,cfg.host_checkpoints),states_(cfg.states),
          timer_(lead_ && !cfg.graphs && std::getenv("CLOUDSLLM_TIMELINE") &&
                 std::string_view(std::getenv("CLOUDSLLM_TIMELINE"))=="1") {}

    void monitor(Statistics& stats) { stats_=&stats; }

    std::vector<Result> call(Command cmd,const HostStep* h=nullptr,
                             std::span<const Residency::Copy> moves={}) {
        auto head = lead_ ? at::from_blob(&cmd,{5},at::kInt).to(opts_) : at::empty({5},opts_);
        group_.broadcast(head);
        if (lead_) timer_.poll();
        if (!lead_) std::memcpy(&cmd,head.cpu().const_data_ptr(),sizeof(cmd));
        if (cmd.op==Op::evict || cmd.op==Op::restore) {
            static_assert(sizeof(Residency::Copy)==2*sizeof(int));
            auto list=at::empty({cmd.batch,2},opts_);
            Tensor host;
            if (lead_) {
                TORCH_CHECK(int(moves.size())==cmd.batch);
                host=at::empty({cmd.batch,2},at::TensorOptions().device(at::kCPU).dtype(at::kInt));
                std::memcpy(host.data_ptr(),moves.data(),moves.size_bytes());
                timer_.start(cmd.batch,0,cmd.span,0,cmd.op==Op::evict?"evict":"restore",stats_->host_io_us);
                list.copy_(host);
            }
            group_.broadcast(list);
            if (!lead_) host=list.cpu();
            net_.transfer(host,cmd.span,cmd.op==Op::restore);
            if (lead_) timer_.stop();
            return {};
        }
        if (cmd.op==Op::clear) {
            net_.clear(cmd.arg);
            if (draft_) draft_->clear(cmd.arg);
            return {};
        }
        if (cmd.op==Op::clone) {
            if (cmd.batch>=states_ || cmd.arg>=states_) {
                bool restore=cmd.batch>=states_;
                TORCH_CHECK((cmd.arg>=states_)!=restore);
                int gpu=restore?cmd.arg:cmd.batch;
                int host=(restore?cmd.batch:cmd.arg)-states_;
                if (lead_) timer_.start(1,0,0,0,restore?"checkpoint_load":"checkpoint_save",
                                        stats_->checkpoint_io_us);
                checkpoints_.copy(gpu,host,restore);
                if (lead_) {
                    timer_.stop();
                    if (restore) ++stats_->checkpoint_loads;
                    else ++stats_->checkpoint_saves;
                }
            } else {
                net_.copy_state(cmd.batch,cmd.arg);
                if (draft_) draft_->copy_state(cmd.batch,cmd.arg);
            }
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
        auto fp=opts_.dtype(at::kFloat);
        if (lead_) {
            TORCH_CHECK(stats_);
            int64_t visible=std::accumulate(h->lengths.begin(),h->lengths.end(),int64_t(0))*t+
                            int64_t(b)*t*(t+1)/2;
            timer_.start(b,t,cmd.span,visible,verify?"verify":cmd.op==Op::single?"single":"prefill",
                         cmd.op==Op::prefill?stats_->prefill_time_us:stats_->decode_time_us);
        }
        Tensor packed;
        if (verify) {
            auto coins=lead_ ? at::rand({b,9},fp) : at::empty({b,9},fp);
            group_.broadcast(coins);
            packed=verifier_.run(slots,lens,pages,ids,cmd.span,coins);
            if (!lead_) return {};
            timer_.stop();
            packed=packed.cpu();
        } else {
            net_.select(slots,pages,lens);
            auto [logits,taps]=net_.forward(ids.view({b,t}),cmd.span,false,true,true);
            auto counts=at::full({b},t,opts_);
            if (draft_) {
                draft_->select(slots);
                draft_->append(taps,counts);
            }
            if (!lead_) return {};
            timing::mark(timing::Stage::draft);
            if (!cmd.arg) {
                timer_.stop();
                // Make the next admission decision after this wide block,
                // not a second block ahead of actual GPU progress.
                if (cmd.steps>=8192) c10::cuda::getCurrentCUDAStream().synchronize();
                return {};
            }
            auto next=sample_target(logits.squeeze(1),at::rand({b},fp));
            packed=at::stack({counts,next.to(at::kInt)},1);
            timing::mark(timing::Stage::sample);
            timer_.stop();
            packed=packed.cpu();
        }
        timer_.poll();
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
    int slot, anchor=-1, parent=-1;
    size_t cached=0;
    bool started=false;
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

int64_t tick(Clock::time_point t=Clock::now()) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

std::string_view option(const char* name) {
    const char* s=std::getenv(name);
    return s?s:"";
}

class Scheduler {
    Team& team_;
    const Settings& cfg_;
    Residency storage_;
    PagePool pool_;
    PrefixCache cache_;
    std::shared_ptr<Statistics> stats_=std::make_shared<Statistics>();
    Listener listener_;
    std::list<Task> active_;
    std::vector<int> free_;
    std::shared_ptr<Client> head_;
    size_t reserved_=0;
    int rounds_=0;
    schedule::LongPrefill long_prefill_=schedule::long_prefill(option("CLOUDSLLM_LONG_PREFILL"));
    const bool refill_=option("CLOUDSLLM_REFILL")=="1";
    int replenished_=0;
    const bool wide_=option("CLOUDSLLM_WIDE4")=="1";
    const bool fifo_=wide_ && option("CLOUDSLLM_FIFO7")=="1";
    const bool drain_=wide_ && cfg_.prefill_chunk>=8192 &&
        long_prefill_==schedule::LongPrefill::large && option("CLOUDSLLM_DRAIN4")=="1";
    const schedule::Overlap overlap_=wide_ && refill_ && cfg_.prefill_chunk>=8192 &&
        long_prefill_==schedule::LongPrefill::large
        ? schedule::overlap(option("CLOUDSLLM_OVERLAP5")) : schedule::Overlap::off;
    const bool late_=overlap_==schedule::Overlap::sustained && option("CLOUDSLLM_LAST6")=="1";
    const bool pull_=late_ && option("CLOUDSLLM_TAIL7")=="1";
    const bool wide_gap7_=overlap_==schedule::Overlap::sustained && option("CLOUDSLLM_WIDE_GAP7")=="1";
    const bool pair_=schedule::PairWindow::supported(overlap_,cfg_.decode_interval,wide_gap7_) &&
        option("CLOUDSLLM_PAIR7")=="1";
    schedule::PairWindow window_;
    const bool burst7_=overlap_==schedule::Overlap::sustained && option("CLOUDSLLM_BURST7")=="1";
    schedule::BurstWindow burst_window_;
    const bool trace_=option("CLOUDSLLM_PLAN6_LOG")=="1";
    const bool coverage_=option("CLOUDSLLM_PLAN7_LOG")=="1";
    schedule::LastCall last_;
    void activate(std::span<const PagePool::PageId> ids) {
        if (!storage_.enabled() || ids.empty()) return;
        auto transfers=storage_.pin(ids);
        if (!transfers.evict.empty()) {
            team_.call({Op::evict,int(transfers.evict.size()),0,storage_.size(),0},nullptr,transfers.evict);
            stats_->host_writes+=transfers.evict.size();
        }
        if (!transfers.restore.empty()) {
            team_.call({Op::restore,int(transfers.restore.size()),0,storage_.size(),0},nullptr,transfers.restore);
            stats_->host_reads+=transfers.restore.size();
        }
    }
    void ensure(Task& t,int n) {
        auto old=t.sequence.pages().size();
        while (!t.sequence.reserve(n)) {
            if (!cache_.evict()) throw std::logic_error("Active page budget exceeded");
            ++stats_->evictions;
            ++stats_->snapshot_evictions;
            stats_->snapshot_count=cache_.size();
        }
        activate(t.sequence.pages().subspan(old));
    }
    void remove(Task& t) {
        storage_.unpin(t.sequence.pages());
        t.sequence.release();
        reserved_-=t.budget();
        free_.push_back(t.slot);
        if (t.started) --stats_->running;
        else --stats_->queued;
        t.client.reset();
    }
    void admit() {
        if (free_.empty()) return;
        if (!head_) head_=listener_.take(active_.empty());
        if (!head_) return;
        if (head_->disconnected()) {
            ++stats_->cancellations;
            --stats_->queued;
            head_.reset();
            return;
        }
        const auto& req=head_->input;
        auto cost=(req.prompt.size()+req.limit+block+63)/64;
        if (cost>size_t(cfg_.pages)) {
            ++stats_->errors;
            --stats_->queued;
            head_->fail();
            head_.reset();
            return;
        }
        if (reserved_+cost>size_t(cfg_.pages)) return;
        int slot=free_.back();
        free_.pop_back();
        auto match=cache_.lookup(req.prompt);
        if (match) team_.call({Op::clone,match->slot,0,0,slot});
        else team_.call({Op::clear,0,0,0,slot});
        auto seq=match ? std::move(match->pages) : pool_.create();
        activate(seq.pages());
        active_.emplace_back(std::move(head_),slot,std::move(seq));
        if (match) active_.back().parent=match->slot;
        reserved_+=cost;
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
                if (trace_) std::cerr<<"plan6 first ns="<<tick()<<" id="<<c.sequence<<"\n";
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
    bool pressure(const Task& body) const {
        return schedule::pressure(overlap_,stats_->queued.load(),cfg_.prefill_batch,free_.size(),
                                  replenished_,body.started);
    }
    bool admit_short() {
        // Only inspect the head. If long or temporarily out of page budget it
        // stays in head_ for the next ordinary admission. Never wait for work.
        if (!head_) head_=listener_.take(false);
        if (!head_ || !schedule::LastCall::short_prompt(head_->input.prompt.size())) return false;
        auto before=active_.size();
        admit();
        if (active_.size()==before) return false;
        ++replenished_;
        return true;
    }
    bool last_call(int steps) {
        if (!last_.available(steps,replenished_,cfg_.prefill_batch,int(active_.size())-1,
                             cfg_.max_active) || free_.empty() || !stats_->queued.load()) return false;
        if (!admit_short()) return false;
        last_.join();
        return true;
    }
    int fill_burst(std::vector<Task*>& waiting) {
        const auto limit=schedule::BurstWindow::topup(waiting.size(),replenished_,
            stats_->queued.load(),cfg_.prefill_batch,free_.size());
        if (!limit) return 0;
        for (const auto& t:active_) {
            if (!schedule::LastCall::short_prompt(t.client->input.prompt.size()) ||
                (t.anchor<0 && (t.started || t.sequence.committed_tokens()))) return 0;
        }
        const auto before=waiting.size();
        while (waiting.size()-before<limit && admit_short())
            waiting.push_back(&active_.back());
        return int(waiting.size()-before);
    }
    // False means TAIL7 moved a verification here. Do not commit any
    // prefill work: the next iteration must recheck cancellation and load.
    bool try_prefill(std::vector<Task*>& waiting,bool shared,int singles,int gap,int finishing,bool paired,
                     int skipped,bool high,int topped) {
        std::vector<schedule::Pending> info;
        for (auto* row : waiting) {
            info.push_back({int(row->sequence.committed_tokens()),int(row->client->input.prompt.size())});
        }
        const bool alone=wide_ && active_.size()==1 &&
            stats_->queued.load()==uint64_t(!waiting.front()->started);
        const bool allow=shared && !pressure(*waiting.front());
        auto budget=schedule::shared_budget(overlap_,cfg_.prefill_chunk,allow);
        // Check arrivals again at dispatch, even if sustained would allow
        // a small queue to wait through a wide body.
        paired=paired && !stats_->queued.load();
        high=high && schedule::no_backlog(stats_->queued.load(),waiting.front()->started);
        if (paired) budget=schedule::PairWindow::steps;
        // The high-B path changes width only. Do not enable LAST6/TAIL7
        // borrowing here; allow remains the original low-B policy.
        // Change only pure prefill. When a decoder is active the normal
        // sharing and bounded decode-gap policy still governs every call.
        const bool fifo=fifo_ && active_.size()==waiting.size();
        auto plan=schedule::make_plan(info,budget,cfg_.prefill_batch,long_prefill_,alone || allow || paired || high,
                                      fifo ? schedule::PrefillOrder::fifo : schedule::PrefillOrder::grouped);
        bool joined=late_ && allow && !plan.final && waiting.size()==1 && last_call(plan.steps);
        if (joined) {
            auto& task=active_.back();
            waiting.push_back(&task);
            info.push_back({int(task.sequence.committed_tokens()),int(task.client->input.prompt.size())});
            plan=schedule::make_plan(info,budget,cfg_.prefill_batch,long_prefill_);
        }
        const bool eligible=late_ && finishing && last_.can_pull(allow,plan.steps,replenished_,
            stats_->queued.load()!=0,rounds_,cfg_.decode_interval);
        if (pull_ && eligible) return false;
        const int filled=replenished_;
        if (burst7_ && !skipped && !singles && last_.idle())
            burst_window_.committed(info,plan,filled,active_.size(),budget);
        if (!plan.final) {
            replenished_=0;
            last_.advanced(plan.steps);
        }
        int count=plan.steps;
        if (coverage_) {
            // Snapshot the queue before decrementing it for newly started
            // rows. No extra device events or synchronization for tracing.
            const auto queued=stats_->queued.load();
            auto unstarted=std::count_if(waiting.begin(),waiting.end(),[](Task* t){return !t->started;});
            auto first=info[plan.rows.front()];
            std::ostringstream line;
            line<<"plan7 prefill ns="<<tick()<<" rows="<<plan.rows.size()<<" steps="<<count
                <<" start="<<first.start<<" remaining="<<first.remaining()<<" final="<<plan.final
                <<" verify="<<active_.size()-waiting.size()-singles<<" single="<<singles
                <<" pending="<<waiting.size()<<" unstarted="<<unstarted<<" queued="<<queued
                <<" slots="<<free_.size()<<" pages_free="<<cfg_.pages-reserved_
                <<" pressure="<<schedule::pressure(overlap_,queued,cfg_.prefill_batch,free_.size(),
                                                  filled,waiting.front()->started)
                <<" gap="<<gap<<" rounds="<<rounds_<<" filled="<<filled<<" late="<<joined
                <<" finishing="<<finishing<<" eligible="<<eligible<<" credit="<<last_.credit()
                <<" paired="<<paired<<" burst7="<<(skipped>0)<<" skipped="<<skipped
                <<" wide_gap7="<<(high && count>=8192)<<" topup7="<<topped<<" fifo7="<<fifo<<"\n";
            std::cerr<<line.str();
        }
        if (option("CLOUDSLLM_PLAN4_LOG")=="1") {
            std::cerr<<"plan4 rows="<<plan.rows.size()<<" steps="<<count
                     <<" start="<<info[plan.rows.front()].start<<" final="<<plan.final
                     <<" active="<<active_.size()<<" alone="<<alone<<"\n";
        }
        HostStep h;
        for (auto index : plan.rows) {
            auto& task=*waiting[index];
            if (!task.started) {
                ++stats_->admitted;
                stats_->wait_us+=age(*task.client);
                --stats_->queued;
                ++stats_->running;
                task.started=true;
                if (trace_) {
                    auto& c=*task.client;
                    std::cerr<<"plan6 admit ns="<<tick()<<" id="<<c.sequence
                             <<" arrival="<<tick(c.arrival)<<" enqueued="<<tick(c.enqueued)
                             <<" prompt="<<c.input.prompt.size()<<" late="<<joined<<"\n";
                }
            }
            ensure(task,count);
            h.add(task.slot,task.sequence,count);
            auto begin=task.client->input.prompt.begin()+info[index].start;
            h.tokens.insert(h.tokens.end(),begin,begin+count);
        }
        for (auto index : plan.rows) h.table(waiting[index]->sequence,storage_);
        if (trace_) std::cerr<<"plan6 prefill ns="<<tick()<<" id="<<waiting[plan.rows.front()]->client->sequence
                             <<" steps="<<count<<" rows="<<plan.rows.size()<<" final="<<plan.final
                             <<" queued="<<stats_->queued.load()<<" credit="<<last_.credit()<<"\n";
        auto outputs=team_.call({Op::prefill,int(plan.rows.size()),count,h.span,plan.final},&h);
        if (trace_) std::cerr<<"plan6 returned ns="<<tick()<<" steps="<<count<<"\n";
        ++stats_->prefill_passes;
        stats_->prefill_requests+=plan.rows.size();
        stats_->prefill+=plan.rows.size()*count;
        for (size_t i=0;i<plan.rows.size();++i) {
            auto index=plan.rows[i];
            auto& task=*waiting[index];
            auto& seq=task.sequence;
            seq.commit(count);
            int end=info[index].start+count;
            if (end==info[index].boundary()) {
                auto tokens=std::span<const Word>(task.client->input.prompt);
                auto before=cache_.size();
                bool saved=cache_.save(tokens.first(end),seq,[&](int snapshot) {
                    team_.call({Op::clone,task.slot,0,0,snapshot});
                },task.parent);
                if (saved && cache_.size()==before) ++stats_->snapshot_evictions;
                stats_->snapshot_count=cache_.size();
            }
            if (plan.final) emit(task,outputs.at(i));
        }
        if (pair_) window_.committed(!plan.final && waiting.size()==1 ? count : 0,paired);
        return true;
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
        for (auto* r:rows) h.table(r->sequence,storage_);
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
        : team_(team),cfg_(cfg),storage_(cfg.pages,
          ((int64_t(cfg.host_gib)<<30)-int64_t(Checkpoints::slot_bytes)*cfg.host_checkpoints)
          / Residency::page_bytes),
          pool_(storage_.size(),storage_.enabled()?&storage_:nullptr),
          cache_(cfg.max_active,cfg.states-cfg.max_active,cfg.host_checkpoints),
          listener_(cfg.socket,stats_) {
        team_.monitor(*stats_);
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
            std::vector<Task*> verify,single,pending;
            for (auto& t : active_) {
                if (t.anchor<0) pending.push_back(&t);
                else if (t.sequence.committed_tokens()+block>wire::max_context) single.push_back(&t);
                else verify.push_back(&t);
            }
            // By default, finish the current group before admitting another.
            // Rolling admission can refill vacancies once per body advance,
            // even if a long prompt is still pending.
            bool tail=refill_ && std::any_of(pending.begin(),pending.end(),[](const Task* r) {
                return schedule::Pending{int(r->sequence.committed_tokens()),
                                         int(r->client->input.prompt.size())}.tail();
            });
            // Consume before taking anything from the listener. If armed,
            // all pending rows are tails, so can_admit cannot refill here.
            const bool follow=burst7_ && burst_window_.take(pending.size(),active_.size(),
                stats_->queued.load(),last_.idle() && single.empty() && tail && !rounds_) &&
                std::all_of(verify.begin(),verify.end(),[](Task* t) {
                    return schedule::LastCall::short_prompt(t->client->input.prompt.size());
                });
            if (pending.empty()) {
                last_.reset();
                window_.reset();
            }
            if (schedule::can_admit(pending.empty(),refill_,tail,replenished_)) {
                auto previous=pending.size();
                while (int(pending.size())<cfg_.prefill_batch && !free_.empty()) {
                    auto before=active_.size();
                    admit();
                    if (active_.size()==before) break;
                    pending.push_back(&active_.back());
                }
                if (pending.size()>previous) replenished_=int(pending.size()-previous);
            }
            int n=verify.size()+single.size();
            // Recompute the body's tail after admission. The earlier tail
            // flag describes only the group that preceded this refill.
            bool high=false;
            if (wide_gap7_ && n>=12 && pending.size()==1) {
                const auto* body=pending.front();
                high=schedule::wide_gap(overlap_,n,int(single.size()),int(pending.size()),
                    stats_->queued.load(),body->started,last_.idle(),
                    {int(body->sequence.committed_tokens()),int(body->client->input.prompt.size())});
            }
            const bool near_finish=drain_ && !high && n && single.empty() && pending.size()==1 &&
                !tail && !stats_->queued.load() && std::all_of(verify.begin(),verify.end(),[&](Task* r) {
                    return r->client->output.remaining()<=Word(cfg_.decode_interval*block);
                });
            bool shared=schedule::competing(overlap_,n,int(single.size()),int(pending.size()),
                                            tail,pending.empty() || pressure(*pending.front()));
            bool burst=shared && overlap_==schedule::Overlap::balanced;
            int gap=schedule::gap(n,cfg_.max_active,cfg_.decode_interval,near_finish || burst);
            bool paired=false;
            if (pair_ && !pending.empty()) {
                auto* body=pending.front();
                paired=window_.eligible(shared && body->started,n,stats_->queued.load()!=0,
                    last_.idle(),{int(body->sequence.committed_tokens()),int(body->client->input.prompt.size())});
                if (paired) gap=schedule::PairWindow::interval;
            }
            // Only extend the first fresh group when its prefill is due,
            // before LAST6 can consume a credit. No extra decode or refill.
            int topped=0;
            if (burst7_ && pending.size()>=schedule::BurstWindow::minimum && !follow &&
                single.empty() && last_.idle() && rounds_>=gap)
                topped=fill_burst(pending);
            if (late_) {
                bool ready=last_.credit() && single.empty() &&
                    std::any_of(pending.begin(),pending.end(),[](Task* t) {
                        return !t->started && schedule::LastCall::short_prompt(t->client->input.prompt.size());
                    });
                if (coverage_ && last_.credit())
                    std::cerr<<"plan7 credit ns="<<tick()<<" used="<<(ready && gap==1)<<"\n";
                gap=last_.next_gap(gap,ready);
                if (trace_ && ready && n && !gap) std::cerr<<"plan6 redeem ns="<<tick()<<"\n";
            }
            int skipped=follow ? gap : 0;
            if (follow) gap=0;
            int finishing=0;
            if (coverage_ || (pull_ && shared && rounds_>=gap))
                finishing=std::count_if(verify.begin(),verify.end(),[](Task* t) {
                    return schedule::LastCall::finishing(t->client->input.prompt.size(),
                                                         t->client->output.remaining());
                });
            bool pulled=false;
            if (!pending.empty() && rounds_>=gap) {
                if (try_prefill(pending,schedule::widen(overlap_,shared,n,cfg_.max_active),
                                int(single.size()),gap,finishing,paired,skipped,high,topped)) {
                    rounds_=0;
                    continue;
                }
                pulled=true;
            }
            if (n) {
                const auto start=coverage_ ? tick() : 0;
                const auto completed=coverage_ ? stats_->completed.load() : 0;
                const auto cancelled=coverage_ ? stats_->cancellations.load() : 0;
                int span=0;
                if (coverage_) for (auto* t:verify)
                    span=std::max(span,int(t->sequence.committed_tokens())+block);
                if (trace_) std::cerr<<"plan6 decode ns="<<tick()<<" rows="<<n
                                     <<" moved="<<(last_.joined() || pulled)<<"\n";
                decode(verify,true);
                decode(single,false);
                if (coverage_) {
                    std::ostringstream line;
                    line<<"plan7 decode ns="<<start<<" end="<<tick()<<" verify="<<verify.size()
                        <<" single="<<single.size()<<" span="<<span<<" pending="<<pending.size()
                        <<" gap="<<gap<<" rounds="<<rounds_<<" late="<<last_.joined()
                        <<" finishing="<<finishing<<" pulled="<<pulled
                        <<" paired="<<paired
                        <<" completed="<<stats_->completed.load()-completed
                        <<" cancelled="<<stats_->cancellations.load()-cancelled<<"\n";
                    std::cerr<<line.str();
                }
                last_.decoded(pulled);
                ++stats_->decode_passes;
                rounds_=std::min(rounds_+1,paired ? schedule::PairWindow::interval : cfg_.decode_interval);
            }
        }
    }
};
} // namespace

void serve(Network& net, Draft* draft, Parallel& group, const Settings& cfg) {
    c10::InferenceMode guard;
    TORCH_CHECK(cfg.max_active>=1 && cfg.max_active<=48 && cfg.states>=cfg.max_active &&
                cfg.states<=240 && cfg.prefill_chunk>0 && cfg.prefill_chunk<=16384 &&
                cfg.decode_interval>0 && cfg.prefill_batch>=1 && cfg.prefill_batch<=48 && cfg.pages>=1 &&
                cfg.host_gib>=0 && cfg.host_gib<=230 && cfg.host_checkpoints>=0 &&
                cfg.host_checkpoints<=2048 && (!cfg.host_checkpoints ||
                (int64_t(cfg.host_gib)<<30)>=int64_t(Checkpoints::slot_bytes)*cfg.host_checkpoints+
                (int64_t(cfg.pages)+1)*Residency::page_bytes));
    Team team(net,draft,group,cfg);
    if (group.rank()==0) Scheduler(team,cfg).loop();
    else for (;;) team.call({});
}
} // namespace cloudsllm
