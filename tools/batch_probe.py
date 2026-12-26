"""Long-context TP8/DCP8 and DP8 diagnostic. Never used for AgentX scoring.

Synthetic prefixes are shared by the stress batch. Verify uses true draft
proposals and correction with fresh uniforms. Replaying identical inputs
checks capture, cache restore and candidate ownership. No HTTP traffic.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from network_probe import C, checkpoint, rendezvous, report


def ints(seq):
    return torch.tensor(seq, dtype=torch.int32, device="cuda")


class Probe:
    def __init__(self, args, group, rank):
        self.a, self.group, self.rank = args, group, rank
        self.b = args.batch
        self.master = 2*self.b
        self.slots = torch.arange(self.b, device="cuda", dtype=torch.int32)
        self.prefix = 0
        count = max(args.prefix)//64
        self.bank = torch.arange(count, device="cuda", dtype=torch.int32)
        self.suffix = (torch.arange(2*self.b, device="cuda", dtype=torch.int32) + count).view(self.b, 2)
        start = time.monotonic()
        weights = C.Weights(args.model, args.index, rank)
        self.net = C.Network(weights, group, 93)
        self.net.chunked(True)
        self.net.enable_paged(weights, args.pages, args.states)
        del weights
        dw = C.Weights(args.draft, args.draft_index, rank)
        self.draft = C.Draft(dw, self.net.embedding, self.net.head, args.states)
        del dw
        self.net.clear(self.master)
        self.draft.clear(self.master)
        self.meter = C.Profile()
        self.checkpoints = C.Checkpoints(self.net, self.draft, 9)
        self.eager = C.Verify(self.net, self.draft, group, True, 0)
        self.graph = (C.Verify(self.net, self.draft, group, True, 0, args.draft_graph_rows)
                      if args.draft_graph_rows else
                      C.Verify(self.net, self.draft, group, True, len(args.prefix)))
        checkpoint(group, rank, start, "probe_loaded")
        self.memory()

    def memory(self):
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        data = torch.tensor([free/2**30, total/2**30, torch.cuda.max_memory_reserved()/2**30],
                            dtype=torch.float32, device="cuda")
        stats = self.group.gather(data)
        report(self.rank, "memory", min_device_free_gib=stats[:, 0].min().item(),
               device_gib=stats[0, 1].item(), max_torch_reserved_gib=stats[:, 2].max().item())

    def random(self, shape, ids=False):
        x = (torch.randint(10, 150000, shape, device="cuda") if ids
             else torch.rand(shape, device="cuda"))
        self.group.broadcast(x)
        return x

    def pages(self, b, extra):
        prefix = self.bank[:self.prefix//64].view(1, -1).expand(b, -1)
        return torch.cat([prefix, self.suffix[:b, :extra]], 1)

    def alignment(self):
        prompt = json.loads(self.a.input.read_text())["input_ids"]
        assert 0 < len(prompt) <= min(2048, self.bank.numel()*64)-16
        ids = torch.tensor([prompt], device="cuda")
        self.net.clear(0)
        self.net.select(ints([0]), self.bank[:(len(prompt)+16+63)//64].view(1, -1), ints([0]))
        output = []
        for i in range(16):
            scores, _ = self.net.forward(ids, len(prompt)+i)
            assert torch.isfinite(scores).all()
            ids = scores.argmax(-1)
            output.append(ids)
        out = torch.cat(output, 1)
        assert torch.equal(self.group.gather(out), out.expand(8, 1, 16))
        expected = self.a.expected
        exact = sum(i == j for i, j in zip(out[0].tolist(), expected)) if expected else None
        report(self.rank, "paged_alignment", top1_count=exact, n=16)
        if expected and exact != 16:
            report(self.rank, "alignment_review", first_mismatch=next(
                i for i, j in enumerate(expected) if out[0, i].item() != j))

    def prefill(self, until):
        slot = ints([self.master])
        timings = []
        start = self.prefix
        steps = 0
        while self.prefix < until:
            n = min(self.a.chunk, until-self.prefix)
            data = self.random((1, n), True)
            old = self.prefix
            self.prefix += n
            self.net.select(slot, self.pages(1, 0), ints([old]))
            self.draft.select(slot)
            detailed = self.rank == 0 and (until == self.prefix or steps == 1)
            torch.cuda.synchronize()
            begin = time.monotonic()
            if detailed:
                self.meter.start(1, n, self.prefix, old*n + n*(n+1)//2, False)
            logits, features = self.net.forward(data, self.prefix, False, True, True)
            self.draft.append(features, ints([n]))
            if detailed:
                self.meter.stop()
            torch.cuda.synchronize()
            timings.append(time.monotonic()-begin)
            if detailed:
                assert self.meter.milliseconds() > 0
            assert torch.isfinite(logits).all() and self.net.lengths.item() == self.prefix
            steps += 1
            if steps % 16 == 0 or self.prefix == until:
                report(self.rank, "cold_prefill", start=start, end=self.prefix, chunk=self.a.chunk,
                       seconds=sum(timings), new_tokens_s=(self.prefix-start)/sum(timings),
                       last_chunk_s=timings[-1], median_chunk_s=statistics.median(timings))

    def host_check(self):
        """Rearrange complete pages through mapped host memory and reread."""
        def follow():
            self.net.copy_state(self.master, 0)
            self.net.select(ints([0]), self.pages(1, 1), ints([self.prefix]))
            return self.net.forward(ints([[42]]).long(), self.prefix+1)[0]
        ref = follow()
        count = self.prefix//64
        ids = self.bank[:count].cpu()
        addresses = torch.arange(count, dtype=torch.int32)
        before = torch.stack([ids, addresses], 1)
        after = torch.stack([ids.flip(0), addresses], 1)
        for restore, op in enumerate([before, after]):
            torch.cuda.synchronize()
            start = time.monotonic()
            self.net.transfer(op, len(self.bank), bool(restore))
            torch.cuda.synchronize()
            report(self.rank, "host_restore" if restore else "host_store",
                   pages=count, seconds=time.monotonic()-start)
        self.bank[:count].copy_(after[:, 0])
        out = follow()
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        report(self.rank, "host_round_trip", positions=self.prefix, logits_exact=True)

    def snapshot(self):
        # The last two positions in the first page make a five-token block
        # cross a page boundary. Every live row has different trailing tokens.
        b = self.b
        for i in range(b):
            self.net.copy_state(self.master, i)
            self.draft.copy_state(self.master, i)
        self.net.select(self.slots, self.pages(b, 1), ints([self.prefix]*b))
        self.draft.select(self.slots)
        x = self.random((b, 62), True)
        logits, aux = self.net.forward(x, self.prefix+62, False, True, True)
        self.draft.append(aux, ints([62]*b))
        assert torch.isfinite(logits).all()
        for i in range(b):
            self.net.copy_state(i, b+i)
            self.draft.copy_state(i, b+i)
        return logits.argmax(-1).flatten()

    def restore(self, rows=None):
        for i in range(rows or self.b):
            self.net.copy_state(self.b+i, i)
            self.draft.copy_state(self.b+i, i)

    def rollback(self):
        # State-transition test only, separate from all speculative calls.
        b = 3
        rows, pages, offset = self.slots[:b], self.pages(b, 2), self.prefix+62
        x, last = self.random((b, 5), True), self.random((b, 1), True)
        def reset():
            self.restore(b)
            self.net.select(rows, pages, ints([offset]*b))
        reset()
        self.net.forward(x, offset+5, True, False, False)
        lengths = [1, 3, 5]
        self.net.commit(ints(lengths))
        actual = self.net.forward(last, offset+6)[0]
        assert self.net.lengths.tolist() == [offset+i+1 for i in lengths]
        for i, n in enumerate(lengths):
            reset()
            self.net.forward(x[:, :n].contiguous(), offset+5)
            ref = self.net.forward(last, offset+6)[0]
            a, b0 = actual[i].float(), ref[i].float()
            cos = torch.nn.functional.cosine_similarity(a, b0, -1).item()
            report(self.rank, "cross_page", prefix=self.prefix, kept=n, cosine=cos,
                   top1_equal=a.argmax().item() == b0.argmax().item(), max_abs=(a-b0).abs().max().item())
            assert cos > .97

    def verify(self, anchors):
        b, span = self.b, self.prefix+67
        pages = self.pages(b, 2)
        def once(executor, coins, profile=False, next_check=False, paired=False):
            self.restore()
            lengths = ints([span-5]*b)
            torch.cuda.synchronize()
            start = time.monotonic()
            if not self.rank and profile:
                self.meter.start(b, 5, span, b*(5*span-10), True)
            result = executor.run(self.slots, lengths, pages, anchors, span, coins)
            if not self.rank and profile:
                self.meter.stop()
            torch.cuda.synchronize()
            elapsed = (time.monotonic()-start)*1000
            if not self.rank and profile:
                assert self.meter.milliseconds() > 0
            assert not self.net.error.item()
            keep = result[:, 0]
            assert ((keep >= 1) & (keep <= 5)).all()
            assert torch.equal(self.group.gather(result), result.expand(8, b, 6))
            if next_check:
                self.net.select(self.slots, pages, (span-5+keep).contiguous())
                after = self.net.forward(result[:, 5:].long().contiguous(), span+1)[0]
                assert torch.isfinite(after).all()
                return result.clone(), after
            return (elapsed, result.clone()) if paired else elapsed

        def measure(executor, n):
            return [once(executor, self.random((b, 9))) for _ in range(n)]

        coins = self.random((b, 9))
        gold, scores = once(self.eager, coins, True, True)
        if self.a.host_check:
            # Test one row per active owner, on all ranks. Clearing only a
            # draft length would leave the bytes in the old ring buffer.
            stride = (b+7)//8
            owners = list(range(0, b, stride))
            for j, i in enumerate(owners):
                self.checkpoints.copy(b+i, j, False)
                self.net.clear(b+i)
                self.draft.copy_state(self.master, b+i)
            for j, i in enumerate(owners):
                self.checkpoints.copy(b+i, j, True)
                self.checkpoints.copy(b+i, 8, False)
                assert self.checkpoints.equal(j, 8)
            restored, after = once(self.eager, coins, False, True)
            torch.testing.assert_close(gold, restored, atol=0, rtol=0)
            torch.testing.assert_close(scores, after, atol=0, rtol=0)
            report(self.rank, "checkpoint_replay", prefix=self.prefix, rows=len(owners), exact=True)
        latency = measure(self.eager, self.a.samples)
        report(self.rank, "eager", batch=b, span=span, median_ms=statistics.median(latency),
               min_ms=min(latency), n=len(latency))
        if self.a.draft_graph_rows:
            from draft_graph_probe import run
            return run(self, anchors, coins, gold, scores, once)
        if not self.a.graph:
            return
        startup = measure(self.graph, 8)
        current, logits = once(self.graph, coins, False, True)
        # Same uniforms and input state must reproduce the eager block.
        equal = (current == gold).all(1)
        cos = torch.nn.functional.cosine_similarity(scores.float(), logits.float(), -1)
        report(self.rank, "graph_replay", prefix=self.prefix, capture_pass_ms=startup[-1],
               exact_rows=equal.sum().item(), total_rows=b, cosine_min=cos.min().item(),
               top1_equal=(scores.argmax(-1)==logits.argmax(-1)).sum().item())
        if not equal.all() or cos.min().item() < .995:
            raise AssertionError("Graph/eager verification divergence")
        latency = measure(self.graph, self.a.samples)
        report(self.rank, "graph", batch=b, span=span, median_ms=statistics.median(latency),
               min_ms=min(latency), n=len(latency))

    def compare_chunks(self):
        """Replay a 4096-token continuation without modifying any shared prefix.

        Run last so the extra draws and reuse of suffix pages never influence
        the normal long-context checks. Include draft cache updates in the time.
        """
        length = 4096
        slot = ints([0])
        data = self.random((1, length), True)
        pages = torch.cat([self.bank, self.suffix.flatten()[:length//64]]).view(1, -1)
        sizes = [1024, 2048, 4096]
        times = {n: [] for n in sizes}
        golden = None
        for i in range(4):
            # One untimed warm-up, then rotate which size runs first.
            order = (i-1) % len(sizes) if i else 0
            for n in sizes[order:] + sizes[:order]:
                self.net.copy_state(self.master, 0)
                self.draft.copy_state(self.master, 0)
                self.draft.select(slot)
                counts = ints([n])
                calls = []
                for j in range(0, length, n):
                    start = self.prefix+j
                    calls.append((data[:, j:j+n], pages[:, :(start+n)//64],
                                  ints([start]), start+n))
                torch.cuda.synchronize()
                begin = time.monotonic()
                for x, table, lens, end in calls:
                    self.net.select(slot, table, lens)
                    logits, taps = self.net.forward(x, end, False, True, True)
                    self.draft.append(taps, counts)
                torch.cuda.synchronize()
                ms = (time.monotonic()-begin)*1000
                elapsed = self.group.gather(torch.tensor([ms], device="cuda")).max().item()
                assert not self.net.error.item() and self.net.lengths.item() == self.prefix+length
                scores = logits.float().flatten()
                assert torch.isfinite(scores).all()
                if golden is None:
                    golden = scores.clone()
                cos = torch.nn.functional.cosine_similarity(golden, scores, dim=0).item()
                same = golden.argmax().item() == scores.argmax().item()
                report(self.rank, "chunk_check", prefix=self.prefix, chunk=n, repetition=i,
                       total_ms=elapsed, cosine=cos, top1_equal=same)
                if cos <= .97:
                    raise AssertionError("Chunking divergence")
                if i:
                    times[n].append(elapsed)
        for n in sizes:
            report(self.rank, "chunk_timing", prefix=self.prefix, chunk=n,
                   tokens=length, median_ms=statistics.median(times[n]), samples_ms=times[n])
        self.memory()

    def execute(self):
        if self.a.input:
            self.alignment()
        for n in self.a.prefix:
            self.prefill(n)
            if self.a.host_check:
                self.host_check()
            anchors = self.snapshot()
            self.rollback()
            self.verify(anchors)
            self.memory()
        if self.a.compare_chunks:
            self.compare_chunks()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "index", "draft", "draft-index"):
        p.add_argument("--"+k, required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--expected", nargs=16, type=int)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--states", type=int, default=240)
    p.add_argument("--pages", type=int, default=159952)
    p.add_argument("--prefix", type=int, nargs="+", default=[4096, 32768])
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--draft-graph-rows", choices=("5", "6", "5,6"))
    p.add_argument("--host-check", action="store_true")
    p.add_argument("--compare-chunks", action="store_true")
    args = p.parse_args()
    if (not 3 <= args.batch <= 48 or not 2*args.batch < args.states <= 240 or
            not 64 <= args.chunk <= 4096 or args.chunk%64 or args.samples <= 0 or
            not all(2112 <= n <= (1<<20)-128 and n%64 == 0 for n in args.prefix)
            or args.prefix != sorted(set(args.prefix)) or len(args.prefix)>32
            or args.pages < max(args.prefix)//64 + 2*args.batch):
        p.error("Invalid shape, page count or prefix lengths")
    if args.compare_chunks and (args.batch < 32 or max(args.prefix)+4096 > 1<<20):
        p.error("Chunk comparison needs 64 suffix pages and room for 4096 more tokens")
    if args.draft_graph_rows and (args.graph or args.states < 3 * args.batch + 1 or
                                  str((args.batch + 7) // 8) not in args.draft_graph_rows.split(",")):
        p.error("Select the local DP width, disable --graph and provide at least 3*batch+1 states")
    if args.graph and os.environ.get("CLOUDSLLM_MOE_PROFILE") == "1":
        p.error("Graph capture cannot include synchronous route tracing")
    if any(k.startswith("SGLANG_SIMULATE_ACC_") for k in os.environ):
        p.error("Unset simulated acceptance variables")
    group, rank = rendezvous()
    torch.set_num_threads(4)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(8831)
        probe = Probe(args, group, rank)
        probe.execute()
        dist.barrier()
        report(rank, "diagnostic_done")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
