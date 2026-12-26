"""Single-GPU byte checks and CUDA graph diagnostics. See docs/kda-opt.md."""

import argparse
import json
from pathlib import Path
import statistics

import torch

from tools import kda
from tools.weight_map import read_header


def equal(name, a, b):
    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise AssertionError(f"{name} byte mismatch")


def same_state(a, b):
    equal("FP32 state", a.memory, b.memory)
    equal("convolution history", a.history, b.history)


def random_state(rows):
    return kda.State(torch.randn(rows, 12, 128, 128, device="cuda") * .03,
                     torch.randn(rows, 3, 3, 12, 128, device="cuda").bfloat16())


def inputs(steps, bias=-2, shard=None):
    b = 48 if steps == 5 else 1

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    if shard is not None:
        return shard.project(rand(b, steps, kda.HIDDEN).bfloat16()), shard.params
    x = kda.Projected(*(rand(b, steps, 12, 128).bfloat16() for _ in range(5)),
                      rand(b, steps, 12).bfloat16())
    p = kda.Parameters(rand(3, 12, 128, 4) / 2, rand(12) / 2, rand(12, 128) + bias, rand(128))
    return x, p


def load_shard(path):
    index = {name: (dtype, shape, start, length)
             for name, dtype, shape, start, length in read_header(path)}
    storage = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)

    def read(name):
        dtype, shape, start, length = index["language_model.model.layers.0.self_attn." + name]
        return storage[start:start + length].view({"BF16": kda.BF, "F32": kda.FP}[dtype]).view(shape)

    return kda.Shard(read, rank=7, world=8, device="cuda")


class Invocation:
    """All graph storage stays live, including the raw QKV and device controls."""

    def __init__(self, lib, data, state, slots, mode):
        x, p = self.data = data
        b, t, h = kda._validate(x, p, state, slots)
        self.state, self.slots = state, slots
        self.stream = torch.cuda.current_stream().cuda_stream
        self.out = torch.empty_like(x.q)
        fast = mode != "base"
        self.fast, self.prefill = fast, t > 5
        if self.prefill:
            self.run = lib.cloudsllm_kda_packed if fast else lib.cloudsllm_kda_prefill
            n = lib.cloudsllm_kda_workspace(b, t, h)
            self.scratch = torch.empty(n, dtype=torch.uint8, device=x.q.device)
            self.gemm = torch.stack((x.q, x.k, x.v, x.g), dim=2)
            if fast:
                q, k, v, g = self.gemm.unbind(2)
            else:
                self.planar = torch.empty((4, b, t, h, 128), dtype=x.q.dtype, device=x.q.device)
                q, k, v, g = self.planar.unbind(0)
            x = kda.Projected(q, k, v, x.f, g, x.b)
        else:
            self.run = (lib.cloudsllm_kda_verify5 if mode in ("all", "verify")
                        else lib.cloudsllm_kda_forward)
            self.replay = (lib.cloudsllm_kda_replay4 if mode in ("all", "commit")
                           else lib.cloudsllm_kda_commit)
            self.scratch = torch.empty(b, t, h, 3, 128, dtype=kda.FP, device=x.q.device)
            self.invalid = torch.zeros((), device=x.q.device, dtype=torch.int32)
            self.keep = torch.arange(b, device=x.q.device, dtype=torch.int32) % 6
        self.scratch.view(torch.uint8).fill_(0x5a if fast else 0xa5)
        self.out.view(torch.uint8).fill_(0x5a if fast else 0xa5)
        self.args = kda._Arguments(
            *(s.data_ptr() for s in (*x, *p, state.memory, state.history, self.out)),
            None if self.prefill else self.scratch.data_ptr(), b, t, h,
            slots.data_ptr() if slots is not None else None)

    def layout(self):
        self.planar.copy_(self.gemm.movedim(2, 0))

    def forward(self):
        if self.prefill:
            if not self.fast:
                self.layout()
            kda._status(self.run(self.args, self.scratch.data_ptr(), self.scratch.numel(), self.stream))
        else:
            kda._status(self.run(self.args, self.stream))

    def commit(self):
        kda._status(self.replay(self.args, self.keep.data_ptr(), self.invalid.data_ptr(), self.stream))


def capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    return graph


def pair(kernels, data, rows, slots, mode):
    state = random_state(rows)
    return (Invocation(kernels[0].lib, data, state, slots, "base"),
            Invocation(kernels[1].lib, data, state.clone(), slots, mode))


def compare(old, new):
    equal("output", old.out, new.out)
    equal("tiles" if old.prefill else "journal", old.scratch, new.scratch)
    if not torch.isfinite(new.out).all() or not torch.isfinite(new.state.memory).all():
        raise AssertionError("Non-finite output or state")
    same_state(old.state, new.state)


def check(kernels, mode, steps, bias=-2, shard=None):
    prefill = steps > 5
    data = inputs(steps, bias, shard)
    slots = torch.tensor([2], dtype=torch.int32, device="cuda") if prefill else \
        torch.arange(239, 0, -5, dtype=torch.int32, device="cuda")
    old, new = pair(kernels, data, 4 if prefill else 240, slots, mode)
    for iteration in range(2 if prefill else 3):
        before = old.state.clone()
        if not iteration:
            old.forward()
            new.forward()
        else:
            if iteration == 1:
                graph = capture(new.forward)
                if not prefill:
                    replay = capture(new.commit)
            # Reuse the captured graph with different slot and prefix values.
            slots.sub_(1)
            old.forward()
            graph.replay()
        compare(old, new)
        if prefill:
            continue
        same_state(before, new.state)
        if iteration:
            old.keep.copy_(old.keep.roll(1))
        invalid = iteration == 2
        if invalid:
            old.keep[0], old.keep[1] = -1, 6
        new.keep.copy_(old.keep)
        old.commit()
        if iteration:
            replay.replay()
        else:
            new.commit()
        if int(new.invalid) != int(invalid) or int(old.invalid) != int(invalid):
            raise AssertionError("Incorrect invalid-prefix flag")
        same_state(old.state, new.state)
        skipped = slots[(new.keep < 1) | (new.keep > 5)].long()
        equal("rollback state", before.memory[skipped], new.state.memory[skipped])
        equal("rollback history", before.history[skipped], new.state.history[skipped])
        # The same replacement input after rejection must read an identical state.
        if not invalid:
            x, p = data
            tail = kda.Projected(*(field[:, -1:].contiguous() for field in x))
            a = kernels[0].forward(tail, p, old.state, slots=slots)[0]
            b = kernels[1].forward(tail, p, new.state, slots=slots)[0]
            equal("replacement output", a, b)
            same_state(old.state, new.state)
    source = "layer-0 rank-7" if shard else f"synthetic bias={bias}"
    print(f"PASS {mode} T={steps} {source} eager + graph exact", flush=True)


def bench(kernels, mode, steps, full=False):
    # Rotate state/journal storage beyond a single hot cache footprint. The
    # synthetic keep vector only controls arithmetic volume in this unit test.
    verify = steps == 5
    count = 8 if verify else 4
    slots = torch.randperm(48 if verify else 1, device="cuda", dtype=torch.int32)
    pairs = [pair(kernels, inputs(steps), len(slots), slots, mode) for _ in range(count)]
    labels = ("verify", "commit") if verify else ("prefill_including_layout",)
    graphs, samples = [], []
    for fast in (0, 1):
        runs = [row[fast] for row in pairs]
        for run in runs:
            if verify:
                if full:
                    run.keep.fill_(5)
                else:
                    run.keep.copy_(torch.arange(48, device="cuda", dtype=torch.int32) % 5 + 1)
            run.forward()
            if verify:
                run.commit()
        stages = [capture(lambda: [r.forward() for r in runs])]
        if verify:
            stages.append(capture(lambda: [r.commit() for r in runs]))
        graphs.append(stages)
        samples.append([[] for _ in stages])

    # Alternate AB/BA. First two rounds warm both graphs. One event per
    # stage boundary, dividing elapsed time by the number of invocations.
    for i in range(12):
        for fast in ((0, 1) if i % 2 == 0 else (1, 0)):
            events = [torch.cuda.Event(enable_timing=True) for _ in range(len(labels) + 1)]
            events[0].record()
            for graph, end in zip(graphs[fast], events[1:]):
                graph.replay()
                end.record()
            events[-1].synchronize()
            if i >= 2:
                for stage, start, end in zip(samples[fast], events, events[1:]):
                    stage.append(start.elapsed_time(end) * 1000 / count)
    for old, new in pairs:
        compare(old, new)
    for stage, old, new in zip(labels, *samples):
        print(json.dumps(dict(mode=mode, stage=stage, steps=steps, batch=len(slots), calls_per_sample=count,
                              synthetic_keep=("5" if full else "1..5") if verify else None,
                              baseline_us=old, candidate_us=new,
                              baseline_p50_us=statistics.median(old),
                              candidate_p50_us=statistics.median(new),
                              speedup=statistics.median(old) / statistics.median(new))))
    if not verify:
        runs = [p[0] for p in pairs]
        layout = capture(lambda: [r.layout() for r in runs])
        values = []
        for _ in range(11):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            layout.replay()
            end.record()
            end.synchronize()
            values.append(begin.elapsed_time(end) * 1000 / count)
        print(json.dumps(dict(mode=mode, stage="layout_only", steps=steps, batch=1, calls_per_sample=count,
                              baseline_us=values[1:], baseline_p50_us=statistics.median(values[1:]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--first-shard", type=Path)
    parser.add_argument("--baseline", type=Path, help="Optional library built from an unmodified checkout")
    parser.add_argument("--only", choices=("all", "prefill", "verify", "commit"), default="all")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(7246)
    torch.set_num_threads(2)
    kernel = kda.Cuda(args.library)
    kernels = (kda.Cuda(args.baseline) if args.baseline else kernel, kernel)
    lib = kernel.lib
    lib.cloudsllm_kda_packed.argtypes = lib.cloudsllm_kda_prefill.argtypes
    lib.cloudsllm_kda_verify5.argtypes = lib.cloudsllm_kda_forward.argtypes
    lib.cloudsllm_kda_replay4.argtypes = lib.cloudsllm_kda_commit.argtypes
    mode = args.only
    shapes = (2048, 4096) if mode == "prefill" else (5,) if mode != "all" else (2048, 4096, 5)
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in shapes:
            for bias in (-2, 1000, -1000):
                check(kernels, mode, n, bias)
        if args.first_shard:
            shard = load_shard(args.first_shard)
            for n in shapes:
                check(kernels, mode, n, shard=shard)
        if args.bench:
            for n in shapes:
                bench(kernels, mode, n)
            if 5 in shapes:
                bench(kernels, mode, 5, full=True)
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
