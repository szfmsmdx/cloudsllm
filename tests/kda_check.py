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
