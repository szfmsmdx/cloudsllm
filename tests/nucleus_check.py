"""Check exact FP32 top-p cutoff selection and optional B300 CUDA Graph timing.

  python3 tests/nucleus_check.py
  nvcc -std=c++20 -O3 -arch=sm_103a --shared -Xcompiler -fPIC -Iinclude \
      src/nucleus.cu -o build/libnucleus.so
  python3 tests/nucleus_check.py --library build/libnucleus.so --bench

Benchmarks cover cutoff selection on precomputed probabilities only. Rows 30
and 240 represent one DP8 worker and an entire batch of 48 five-token blocks.
"""
import argparse
import ctypes as ct
from pathlib import Path
import statistics

import torch


VOCAB = 163840
BASE = (127 - 22) << 23
SCALE = 1 << 48


def sorted_cutoff(p, *, exact=True):
    # An independent full sort, with accumulation in FP64 followed by one
    # FP32 rounding for the threshold comparison. Also report where a native
    # FP32 scan rounds differently because of its summation order.
    values = p.sort(-1, descending=True).values
    cdf = values.cumsum(-1, dtype=torch.float64 if exact else torch.float32)
    rank = (cdf.float() < .95).sum(-1, keepdim=True).clamp_max_(p.shape[1] - 1)
    return values.gather(-1, rank)


def radix_reference(p):
    key = p.view(torch.int32).long() - BASE
    mass = (p * SCALE).long()
    prefix = torch.zeros(p.shape[0], 1, device=p.device, dtype=torch.long)
    threshold = int(torch.tensor(.95, dtype=torch.float32).item() * SCALE) - (SCALE >> 25) + 1
    needed = torch.full_like(prefix, threshold)
    for shift, bits in [(18, 10), (9, 9), (0, 9)]:
        bins = 1 << bits
        valid = (key >> (shift + bits)) == prefix
        digits = (key >> shift) & (bins - 1)
        hist = torch.zeros(p.size(0), bins, dtype=torch.long, device=p.device)
        hist.scatter_add_(1, bins - 1 - digits, mass * valid)
        cdf = hist.cumsum(-1)
        chosen = (cdf < needed).sum(-1, keepdim=True)
        needed -= (cdf - hist).gather(1, chosen)
        prefix = (prefix << bits) + bins - 1 - chosen
    return (prefix + BASE).int().view(torch.float32)


class Kernel:
    def __init__(self, path):
        lib = ct.CDLL(str(path.resolve()))
        self.size = lib.cloudsllm_nucleus_workspace
        self.size.argtypes = [ct.c_int, ct.c_int]
        self.size.restype = ct.c_size_t
        self.run = lib.cloudsllm_nucleus_cutoff
        self.run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
                             ct.c_void_p, ct.c_size_t, ct.c_void_p]
        for rows, vocab in [(0, 1), (241, 1), (1, 0), (1, VOCAB + 1)]:
            assert self.size(rows, vocab) == 0

    def __call__(self, p):
        assert p.ndim == 2 and p.is_cuda and p.dtype == torch.float32 and p.is_contiguous()
        rows, vocab = p.shape
        n = self.size(rows, vocab)
        if not n:
            raise ValueError("Invalid nucleus shape")
        work = torch.empty(n, device=p.device, dtype=torch.uint8)
        cutoff = torch.empty(rows, 1, device=p.device)
        rc = self.run(p.data_ptr(), cutoff.data_ptr(), rows, vocab, work.data_ptr(),
                      n, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA top-p launch failed: {rc}")
        return cutoff


def cases(device):
    # The adjacent FP32 values must land on opposite sides of the threshold.
    p = torch.tensor(.95, device=device)
    below = torch.nextafter(p, torch.zeros_like(p))
    above = torch.nextafter(p, torch.ones_like(p))
    high = torch.stack((below, p, above))
    yield torch.stack((high, 1 - high), 1)
    yield torch.tensor([[1., 0., 0., 0.], [.5, .4, .05, .05], [.925, .025, .025, .025]],
                       device=device)
    for vocab in (1, 17, 32, 255, 4095, 4096, 4097, VOCAB):
        x = torch.randn(12, vocab, device=device)
        x[0].zero_()
        x[1, -1] = 80
        x[2] *= 20
        x[3] *= 1e-7
        x[4:8] = x[4:8].bfloat16().float()
        yield x.softmax(-1)
    # Nearly all low-probability values are just above or below the radix
    # lower bound. The selected threshold must still be exact.
    tail = torch.full((2, VOCAB), 2 ** -22, device=device)
    tail[0, 1:] *= .99
    tail[1, 1:] *= 1.01
    tail[:, 0] = 1 - tail[:, 1:].sum(-1)
    yield tail
    if device == "cuda":
        for rows in (30, 240):
            yield torch.randn(rows, VOCAB, device=device, dtype=torch.bfloat16).float().softmax(-1)


def check(select, device):
    count = differences = 0
    for p in cases(device):
        expected = sorted_cutoff(p)
        actual = select(p)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert (actual > 0).all()
        # For every row, the strict prefix is insufficient while the entire
        # boundary tie group reaches or exceeds the requested probability.
        strict = (p * (p > actual)).double().sum(-1).float()
        inclusive = (p * (p >= actual)).double().sum(-1).float()
        assert (strict < .95).all() and (inclusive >= .95).all()
        count += p.size(0)
        differences += int((actual != sorted_cutoff(p, exact=False)).sum())
    print(f"{device}: {count} exact sorted cutoff matches, "
          f"{differences} differences vs native FP32 scan order")


def benchmark(kernel):
    for rows in (30, 240):
        p = torch.randn(rows, VOCAB, device="cuda", dtype=torch.bfloat16).float().softmax(-1)
        for label, run in (("sort", lambda: sorted_cutoff(p, exact=False)),
                           ("radix", lambda: kernel(p))):
            for _ in range(3):
                run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = run()
            graph.replay()
            if label == "radix":
                torch.testing.assert_close(captured, sorted_cutoff(p), rtol=0, atol=0)
            samples = []
            for _ in range(9):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 100)
            print(f"rows={rows} {label} median_us={statistics.median(samples):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if args.bench and not args.library:
        parser.error("--bench needs --library")
    torch.set_num_threads(2)
    torch.manual_seed(3399)
    check(radix_reference, "cpu")
    if args.library:
        kernel = Kernel(args.library)
        with torch.cuda.stream(torch.cuda.Stream()):
            check(kernel, "cuda")
            if args.bench:
                benchmark(kernel)
            torch.cuda.synchronize()
