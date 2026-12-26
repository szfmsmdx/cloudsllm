"""Check the DCP compact attention kernels against the BF16 PyTorch path."""

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
from statistics import median

import torch


HEADS, WIDTH, VALUES = 96, 576, 512
SCALE = 1 / math.sqrt(192)


def reference_probs(scores, invalid):
    mask = invalid[:, None]
    scores = scores.float().mul_(SCALE).masked_fill_(mask, -torch.inf)
    return torch.softmax(scores, -1).masked_fill_(mask, 0).bfloat16()


def inputs(rows, count, device, pattern="full"):
    q = torch.randn(rows, HEADS, WIDTH, dtype=torch.bfloat16, device=device)
    kv = torch.randn(rows, count, WIDTH, dtype=torch.bfloat16, device=device)
    if pattern in ("full", "fp8"):
        # The real gather reads E4M3 KV and expands it to BF16 before attention.
        kv = kv.to(torch.float8_e4m3fn).bfloat16()
    invalid = torch.zeros(rows, count, dtype=torch.bool, device=device)
    if pattern != "full":
        # One padding row, one singleton, one causal prefix and a sparse mask.
        invalid[0] = True
        invalid[1, :-1] = True
        invalid[2, count // 2 + 1:] = True
        invalid[3, 1::3] = True
        if pattern == "equal":
            q.zero_()
        elif pattern == "peak":
            q.mul_(4)
        kv.masked_fill_(invalid[..., None], 0)
    return q, kv, invalid


def cpu_fragments(q, kv, invalid):
    """Emulate the warp permutations on CPU, separately from CUDA execution."""
    rows, count = invalid.shape
    # An MMA consumes two BF16 pairs from each of four eight-value lanes.
    def reorder(t):
        return t.view(*t.shape[:-1], 18, 4, 2, 2, 2).transpose(-4, -3).transpose(-3, -2).flatten(-5)

    logits = torch.bmm(reorder(q).float(), reorder(kv).float().transpose(1, 2)).bfloat16()
    # Tile the softmax over four 64-key slices, eight warps and four pairs.
    groups = (count + 255) // 256
    padded = torch.full((rows, HEADS, groups * 256), -torch.inf)
    padded[..., :count] = logits.float().masked_fill(invalid[:, None], -torch.inf)
    tiled = padded.view(rows, HEADS, groups, 4, 8, 4, 2).mul_(SCALE)
    peak = tiled.amax((2, 3, 4, 5, 6), keepdim=True)
    numer = (tiled - peak.masked_fill(peak.isneginf(), 0)).exp()
    denom = numer.sum((2, 3, 4, 5, 6), keepdim=True)
    probs = (numer / denom.clamp_min(1)).bfloat16().flatten(2)[..., :count]
    # movmatrix forms eight logical columns from four adjacent pairs at
    # column strides of eight. Reassemble the tile in physical output order.
    cols = torch.arange(VALUES).reshape(8, 2, 4, 4, 2).transpose(2, 3).flatten()
    values = kv.index_select(2, cols)
    pv = torch.bmm(probs.float(), values.float()).bfloat16()
    return pv.view(rows, HEADS, 8, 2, 4, 4, 2).transpose(-3, -2).flatten(-5)


def assess(label, actual, expected):
    if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
        raise ValueError(f"{label}: invalid output contract")
    if not torch.isfinite(actual).all().item():
        raise ValueError(f"{label}: nonfinite output")
    error = (actual.float() - expected.float())
    relative = (error.norm() / expected.float().norm().clamp_min(1e-12)).item()
    maximum = error.abs().amax().item()
    # Different K reduction orders can cross BF16 rounding boundaries.
    # Also bound pointwise error so a corrupt head cannot hide in an average.
    if not (relative <= 0.005 and maximum <= 0.0625):
        raise ValueError(f"{label}: relative L2={relative}, max abs={maximum}")
    return dict(rel_l2=relative, max_abs=maximum)


def load(path):
    lib = ct.CDLL(str(path.resolve()))
    pointer, integer = ct.c_void_p, ct.c_int
    lib.compact_softmax.argtypes = [pointer, pointer, integer, integer, pointer]
    lib.compact_attention.argtypes = [pointer, pointer, pointer, pointer, integer, integer, pointer]
    return lib


def check_rc(rc):
    if rc:
        raise RuntimeError(f"compact attention CUDA error {rc}")


def paths(lib, q, kv, invalid):
    rows, count = invalid.shape
    kt = kv.transpose(1, 2)
    values = kv[..., :VALUES]
    stream = torch.cuda.current_stream().cuda_stream
    out = q.new_empty(rows, HEADS, VALUES)
    args = (invalid.data_ptr(), rows, count, stream)
    fused_args = (q.data_ptr(), kv.data_ptr(), invalid.data_ptr(), out.data_ptr(), rows, count, stream)

    def pytorch():
        probs = reference_probs(torch.bmm(q, kt), invalid)
        out.copy_(torch.bmm(probs, values))
        return out

    def softmax():
        scores = torch.bmm(q, kt)
        check_rc(lib.compact_softmax(scores.data_ptr(), *args))
        torch.bmm(scores, values, out=out)
        return out

    def fused():
        check_rc(lib.compact_attention(*fused_args))
        return out

    return {"pytorch": pytorch, "softmax": softmax, "fused": fused}


def correctness(lib, count, pattern):
    device = "cpu" if lib is None else "cuda"
    q, kv, invalid = inputs(4, count, device, pattern)
    if lib is None:
        scores = torch.bmm(q.float(), kv.float().transpose(1, 2)).bfloat16()
        probs = reference_probs(scores, invalid)
        expected = torch.bmm(probs.float(), kv[..., :VALUES].float()).bfloat16()
        results = {"cpu_layout": cpu_fragments(q, kv, invalid)}
    else:
        scores = torch.bmm(q, kv.transpose(1, 2))
        probs = reference_probs(scores, invalid)
        check_rc(lib.compact_softmax(scores.data_ptr(), invalid.data_ptr(), 4, count,
                                     torch.cuda.current_stream().cuda_stream))
        torch.testing.assert_close(scores, probs, atol=1e-7, rtol=0.008)
        assert torch.count_nonzero(scores.masked_select(invalid[:, None])) == 0
        variants = paths(lib, q, kv, invalid)
        expected = variants["pytorch"]().clone()
        results = {key: variants[key]().clone() for key in ("softmax", "fused")}
    for label, result in results.items():
        assess(label, result, expected)
        assert torch.count_nonzero(result[0]) == 0
        torch.testing.assert_close(result[1], kv[1, -1, :VALUES].expand_as(result[1]), atol=0, rtol=0)


def benchmark(lib, rows, count, repeats, graph):
    q, kv, invalid = inputs(rows, count, "cuda")
    variants = paths(lib, q, kv, invalid)
    expected = variants["pytorch"]().clone()
    errors = {k: assess(k, f(), expected) for k, f in variants.items()}
    for f in variants.values():
        for _ in range(3):
            f()
    if graph:
        # One fixed-shape graph per variant. All of them share the same output.
        for name, fn in variants.items():
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
                result = fn()
            result.fill_(float("nan"))
            capture.replay()
            assess(name + "_graph", result, expected)
            variants[name] = capture.replay

    names = list(variants)
    events = {k: [] for k in names}
    for i in range(repeats):
        start = i % len(names)
        for k in names[start:] + names[:start]:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            variants[k]()
            end.record()
            events[k].append((begin, end))
    end.synchronize()
    samples = {k: [a.elapsed_time(b) * 1000 for a, b in pairs] for k, pairs in events.items()}
    durations = {k: median(v) for k, v in samples.items()}
    print(f"rows={rows} count={count} graph={graph} n={repeats}", flush=True)
    for k, t in durations.items():
        print(f"  {k}: median_us={t:.3f} speedup={durations['pytorch']/t:.3f} "
              f"rel_l2={errors[k]['rel_l2']:.6g} max_abs={errors[k]['max_abs']:.6g}", flush=True)
    return dict(rows=rows, count=count, graph=graph, samples_us=samples, error=errors)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--library", type=Path)
    source.add_argument("--cpu", action="store_true", help="Run only the CPU permutation oracle")
    p.add_argument("--rows", type=int, nargs="+", default=[1, 30, 256])
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if not all(1 <= n <= 256 for n in args.rows) or not 1 <= args.count <= 2048:
        p.error("Expected 1..256 rows and 1..2048 keys")
    if not 1 <= args.repeats <= 1000 or (args.cpu and (args.json or args.graph)):
        p.error("Expected 1..1000 repeats. Graphs and timings require CUDA")
    if args.json and args.json.exists():
        p.error("Output already exists")
    torch.manual_seed(2026)
    cases = [(n, "mixed") for n in (1, 7, 16, 17, 64, 255, 256, 257, 512, 513, 1024,
                                    1025, 2047, 2048)]
    cases += [(67, "equal"), (2048, "peak"), (2048, "fp8")]
    if args.cpu:
        torch.set_num_threads(2)
        for case in cases:
            correctness(None, *case)
        print(f"{len(cases)} CPU layout cases passed. CUDA was not exercised.")
        return

    lib = load(args.library)
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in cases:
            correctness(lib, *case)
        print(f"{len(cases)} CUDA correctness cases passed", flush=True)
        results = [benchmark(lib, n, args.count, args.repeats, args.graph) for n in args.rows]
    if args.json:
        with args.json.open("x") as out:
            json.dump(results, out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
