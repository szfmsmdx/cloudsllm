"""DCP8 selection check. Run after building the CUDA extension.

python3 tests/select_check.py --library build/gpu/_cloudsllm.so --bench
The benchmark includes layout conversion for the Torch reference, and uses
the raw post-exchange layout on both paths. No model weights are needed.
"""
import argparse
import ctypes as ct
from pathlib import Path
import statistics
import torch

from dcp_check import Layout, I, P


class Peers(ct.Structure):
    _fields_ = [("data", P * 8)]

K = 2048


class Selector:
    def __init__(self, module):
        lib = ct.CDLL(str(module.resolve()))
        self.space = lib.cloudsllm_select_workspace
        self.space.argtypes = [ct.c_int, ct.c_int]
        self.space.restype = ct.c_size_t
        self.select = lib.cloudsllm_select
        self.select.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p,
                                ct.c_void_p, ct.c_size_t, ct.c_void_p]
        self.select.restype = ct.c_int
        self.push = lib.cloudsllm_push_scores
        self.push.argtypes = [Layout, P, Peers, P]
        self.push.restype = I
        self.rows = lib.cloudsllm_select_rows
        self.rows.argtypes = [Layout, P, I, P, P, ct.c_size_t, P]
        self.rows.restype = I

    def __call__(self, values):
        p, n, span = values.shape
        assert p == 8 and values.is_contiguous() and values.dtype == torch.float32
        size = self.space(n, span)
        assert size > 0
        work = torch.empty(size, device=values.device, dtype=torch.uint8)
        out = torch.empty((n, K), device=values.device, dtype=torch.long)
        rc = self.select(values.data_ptr(), n, span, out.data_ptr(), work.data_ptr(), size,
                         torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA status {rc}")
        return out


def torch_select(values):
    data = values.transpose(0, 1).contiguous().flatten(1)
    best, index = data.topk(K, sorted=False)
    return index.masked_fill_(best.isneginf(), -1)


def verify(values, got):
    # The selected multiset of scores must equal a full sort, and no valid
    # key may occur twice. Padding rows must return -1, never real page IDs.
    data = values.transpose(0, 1).contiguous().flatten(1)
    assert (got >= -1).all()
    ordered = got.sort().values
    assert ((ordered[:, 1:] != ordered[:, :-1]) | (ordered[:, 1:] < 0)).all()
    scores = data.gather(1, got.clamp_min(0)).masked_fill_(got < 0, -torch.inf)
    expected = data.sort(descending=True).values[:, :K]
    torch.testing.assert_close(scores.sort(descending=True).values, expected, rtol=0, atol=0)


def logical(ids, span):
    return torch.where(ids < 0, -1, ids // span + (ids % span)*8)


def check_ragged(selector):
    # Simulate eight peers on one device. Poison the unwritten tail with
    # +inf. Padded queries and short prompts must never read these addresses.
    for b, t, width in [(3, 5, 512), (17, 5, 8200), (2, 64, 4096), (1, 5, 131072)]:
        n = (b*t+7)//8
        lengths = torch.linspace(0, width*8-t, b, device="cuda", dtype=torch.int32)
        lengths[-1] = width*8-t
        order = torch.arange(8*n, device="cuda")
        end = lengths[(order//t).clamp_max(b-1)] + order%t
        end.masked_fill_(order >= b*t, -1)
        scores = torch.randn(8, 8*n, width, device="cuda").mul_(5).round_()
        recv = torch.full((8, 8, n, width), torch.inf, device="cuda")
        peers = Peers((P*8)(*(x.data_ptr() for x in recv)))
        stream = torch.cuda.current_stream().cuda_stream
        layouts = [Layout(None, lengths.data_ptr(), width//8, b, t, 0, width, r) for r in range(8)]
        for r in range(8):
            pos = torch.arange(width, device="cuda")*8+r
            scores[r].masked_fill_(pos[None, :] > end[:, None], -torch.inf)
            assert selector.push(layouts[r], scores[r].data_ptr(), peers, stream) == 0
        for r in range(8):
            expected = selector(scores[:, r*n:(r+1)*n].contiguous())
            actual = torch.empty_like(expected)
            size = selector.space(n, width)
            scratch = torch.empty(size, dtype=torch.uint8, device="cuda")
            assert selector.rows(layouts[r], recv[r].data_ptr(), n, actual.data_ptr(),
                                 scratch.data_ptr(), size, stream) == 0
            torch.testing.assert_close(actual, expected)
        print(f"bounded selector passed B={b} T={t} span={width*8}", flush=True)


def correctness(selector):
    torch.manual_seed(789)
    for width in (256, 264, 512, 4096, 4104, 8240, 32768, 131072):
        # Integer-valued rows ensure ties at the selection boundary.
        values = torch.randn((8, 9, width), device="cuda")
        values[:, 1].zero_()
        values[0, 1, ::2] = -0.
        values[:, 2].mul_(3).round_()
        values[:, 3].neg_().abs_().neg_()
        values[:, 4].fill_(.01)
        for i, n in enumerate((width*8, width*8, width*8, width*8-1, 2049, 2048, 2047, 17, 0)):
            pos = torch.arange(width*8, device="cuda").view(width, 8).t()
            values[:, i].masked_fill_(pos >= n, -torch.inf)
        got = selector(values)
        verify(values, got)
        if width < 131072:
            large = torch.full((8, 13, width*2), -torch.inf, device="cuda")
            large[:, 3:12, :width] = values
            large[:, 0].normal_()
            mixed = selector(large)
            torch.testing.assert_close(logical(mixed[3:12], width*2), logical(got, width))
        print("selector passed", width*8, "positions", flush=True)


def measure(f, x):
    f(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = f(x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(f(x), y)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
    events[0].record()
    for ev in events[1:]:
        graph.replay()
        ev.record()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    sel = Selector(args.library)
    assert all(sel.space(*shape) == 0 for shape in ((0, 256), (1, 257), (1, 131080), (2049, 256)))
    with torch.cuda.stream(torch.cuda.Stream()):
        correctness(sel)
        check_ragged(sel)
        if args.bench:
            for rows, span in ((1, 4096), (30, 4096), (30, 32768), (30, 131072),
                               (256, 4096), (256, 32768), (128, 131072)):
                x = torch.randn((8, rows, span), device="cuda")
                t0, t1 = measure(torch_select, x), measure(sel, x)
                print(f"rows={rows} span={8*span} torch_ms={t0:.4f} radix_ms={t1:.4f}", flush=True)


if __name__ == "__main__":
    main()
