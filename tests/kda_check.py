"""Optional PyTorch KDA checks. Run from the repository root with PYTHONPATH=."""

import argparse
import json
from pathlib import Path
import statistics

import torch

from tools import kda


def part(x, rows, steps):
    return kda.Projected(*(t[rows, steps].contiguous() for t in x))


def compare(actual, expected, label):
    # BF16 conversion can move a convolution across a rounding boundary.
    for name, a, b, limit in (("output", actual[0], expected[0], 0.007),
                              ("state", actual[1].memory, expected[1].memory, 0.003)):
        norm = torch.linalg.vector_norm(b.float())
        err = float(torch.linalg.vector_norm(a.float() - b.float()) / norm.clamp_min(1e-10))
        if not err <= limit:
            raise AssertionError(f"{label} {name} relative L2 {err} > {limit}")
        print(f"{label} {name} relative L2 {err:.6g}")
    torch.testing.assert_close(actual[1].history, expected[1].history, atol=0, rtol=0)


def synthetic(kernel, device):
    batch, steps, heads = 6, 19, 12

    def rand(*shape):
        return torch.randn(*shape, device=device)

    x = kda.Projected(*(rand(batch, steps, heads, 128).bfloat16() for _ in range(5)),
                      rand(batch, steps, heads).bfloat16())
    p = kda.Parameters(rand(3, heads, 128, 4) / 2, rand(heads), rand(heads, 128) - 2,
                       rand(128))
    state = kda.State(rand(batch, heads, 128, 128) * 0.03,
                      rand(batch, 3, 3, heads, 128).bfloat16())
    oracle = state.clone()
    ref_y = kda.reference(x, p, oracle)

    def run(z, s):
        return kernel.forward(z, p, s)[0] if kernel else kda.reference(z, p, s)

    full = state.clone()
    y = run(x, full)
    compare((y, full), (ref_y, oracle), "prefill")
    single = state.clone()
    pieces = [run(part(x, slice(None), slice(t, t + 1)), single) for t in range(steps)]
    compare((torch.cat(pieces, dim=1), single), (y, full), "single-step")
    if not kernel:
        blocked = state.clone()
        chunk_y = kda.chunk_reference(x, p, blocked)
        compare((chunk_y, blocked), (ref_y, oracle), "chunked algebra")
        torch.testing.assert_close(blocked.memory, oracle.memory, atol=3e-6, rtol=2e-5)
        return

    block = part(x, slice(None), slice(0, 5))
    pending_state = state.clone()
    out, pending = kernel.forward(block, p, pending_state, verify=True)
    torch.testing.assert_close(out, y[:, :5], atol=0, rtol=0)
    torch.testing.assert_close(state.memory, pending_state.memory, atol=0, rtol=0)
    torch.testing.assert_close(state.history, pending_state.history, atol=0, rtol=0)
    pending.commit(torch.arange(batch, device=device, dtype=torch.int32))
    try:
        pending.commit(torch.zeros(batch, device=device, dtype=torch.int32))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Duplicate KDA commit")
    correction = part(x, slice(None), slice(5, 6))
    expected = state.clone()
    for keep in range(1, 6):
        row = slice(keep, keep + 1)
        run(part(x, row, slice(0, keep)), kda.State(expected.memory[row], expected.history[row]))
    for step in range(2):
        torch.testing.assert_close(expected.memory, pending_state.memory, atol=0, rtol=0)
        torch.testing.assert_close(expected.history, pending_state.history, atol=0, rtol=0)
        if not step:
            torch.testing.assert_close(run(correction, expected), run(correction, pending_state),
                                       atol=0, rtol=0)
    print("Accepted lengths 0..5 plus a replacement token: exact memory, history and output")

    # Scheduler slots may be sparse, permuted and independent of batch shape.
    slots = torch.tensor([5, 0, 2, 8, 7, 1], dtype=torch.int32, device=device)
    sparse = kda.State.zeros(9, heads, device)
    sparse.memory[slots.long()] = state.memory
    sparse.history[slots.long()] = state.history
    short = part(x, slice(None), slice(0, 4))
    reference = state.clone()
    expected_out = run(short, reference)
    actual_out, _ = kernel.forward(short, p, sparse, slots=slots)
    torch.testing.assert_close(actual_out, expected_out, atol=0, rtol=0)
    block = part(x, slice(None), slice(4, 9))
    expected_out, a = kernel.forward(block, p, reference, verify=True)
    actual_out, b = kernel.forward(block, p, sparse, verify=True, slots=slots)
    torch.testing.assert_close(actual_out, expected_out, atol=0, rtol=0)
    keep = torch.arange(batch, dtype=torch.int32, device=device)
    a.commit(keep)
    b.commit(keep)
    for large, compact in ((sparse.memory, reference.memory), (sparse.history, reference.history)):
        torch.testing.assert_close(large[slots.long()], compact, atol=0, rtol=0)
        assert not large[[3, 4, 6]].count_nonzero().item()
    print("Permuted state slots: exact outputs, committed rows and untouched inactive rows")

    # Match the scheduler's largest active batch with slots spanning many idle
    # rows. Include nonzero FP32 states and non-empty QKV history.
    batch = 48
    slots = torch.arange(239, 0, -5, dtype=torch.int32, device=device)
    sparse = kda.State.zeros(240, heads, device)
    compact = kda.State(rand(batch, heads, 128, 128) * .03,
                        rand(batch, 3, 3, heads, 128).bfloat16())
    sparse.memory[slots.long()] = compact.memory
    sparse.history[slots.long()] = compact.history
    x = kda.Projected(*(rand(batch, 5, heads, 128).bfloat16() for _ in range(5)),
                      rand(batch, 5, heads).bfloat16())
    baseline, a = kernel.forward(x, p, compact, verify=True)
    actual, b = kernel.forward(x, p, sparse, verify=True, slots=slots)
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    keep = torch.arange(batch, dtype=torch.int32, device=device) % 6
    a.commit(keep)
    b.commit(keep)
    for pool, rows in ((sparse.memory, compact.memory), (sparse.history, compact.history)):
        torch.testing.assert_close(pool[slots.long()], rows, atol=0, rtol=0)
        # Slots 4,9,...,239 were the only live ones.
        assert not pool.unflatten(0, (-1, 5))[:, :4].count_nonzero().item()
    print("48 active rows out of 240: exact outputs, commits and inactive rows")


def checkpoint(kernel, path, device):
    # Read only layer zero's KDA tensors, with no safetensors Python dependency.
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 1 <= size <= 1 << 20:
            raise ValueError("Unexpected first shard header size")
        metadata = json.loads(f.read(size))
    data = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)

    def read(key):
        item = metadata["language_model.model.layers.0.self_attn." + key]
        start, end = item["data_offsets"]
        if not 0 <= start < end <= data.numel() - size - 8:
            raise ValueError("Invalid offset")
        dtype = {"BF16": kda.BF, "F32": kda.FP}[item["dtype"]]
        return data[8 + size + start:8 + size + end].view(dtype).view(item["shape"])

    shard = kda.Shard(read, rank=7, world=8, device=device)
    hidden = torch.randn(2, 17, kda.HIDDEN, device=device).bfloat16()
    ref = kda.State.zeros(2, 12, device)
    native = ref.clone()
    oracle_y = kda.reference(shard.project(hidden), shard.params, ref)
    expected = torch.nn.functional.linear(oracle_y.flatten(-2), shard.out)
    y, _ = shard.forward(hidden, native, kernel)
    compare((y, native), (expected, ref), "checkpoint-layer-0-rank-7")


def benchmark(kernel):
    """Time the fused core only, excluding input/output projections and TP sums."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for batch, steps, verify in ((48, 1, False), (48, 5, True), (1, 256, False)):
            heads = 12

            def rand(*shape, dtype=kda.FP):
                return torch.randn(*shape, device="cuda", dtype=dtype)

            x = kda.Projected(*(rand(batch, steps, heads, 128, dtype=kda.BF) for _ in range(5)),
                              rand(batch, steps, heads, dtype=kda.BF))
            p = kda.Parameters(rand(3, heads, 128, 4), rand(heads), rand(heads, 128),
                               rand(128))
            s = kda.State.zeros(batch, heads, "cuda")
            # Commit the whole block as a worst-case write microbenchmark.
            # This is a synthetic state test, not a speculative acceptance metric.
            keep = torch.full((batch,), steps, dtype=torch.int32, device="cuda")

            def launch():
                _, pending = kernel.forward(x, p, s, verify=verify)
                if pending:
                    pending.commit(keep)

            for _ in range(4):
                launch()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launch()
            graph.replay()
            stream.synchronize()
            samples = []
            for _ in range(7):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(20):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end) * 1000 / 20)
            print(f"Synthetic KDA core batch={batch} steps={steps} journal={verify} "
                  f"median_us={statistics.median(samples):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--first-shard", type=Path)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if (args.first_shard or args.bench) and not args.library:
        parser.error("--first-shard / --bench need --library")
    torch.manual_seed(1479)
    torch.set_num_threads(2)
    device = "cuda" if args.library else "cpu"
    kernel = kda.Cuda(args.library) if args.library else None
    synthetic(kernel, device)
    if args.first_shard:
        checkpoint(kernel, args.first_shard, device)
    if args.bench:
        benchmark(kernel)
    if kernel:
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
