"""Compare original / adjacent-query DCP8 scores, one local rank per run."""
import ctypes as ct
from pathlib import Path
import statistics
import sys

import torch
from dcp_check import I, P, Layout


def run(op, b, t, span):
    cols = span//64
    rows = cols*8*b
    past = torch.linspace((span-t)//3, span-t, b, device="cuda", dtype=torch.int32)
    past[-1] = span-t
    pages = torch.randperm(b*cols, device="cuda", dtype=torch.int32)
    spec = Layout(pages.data_ptr(), past.data_ptr(), cols, b, t, rows, span//8, 3)
    options = dict(device="cuda", dtype=torch.bfloat16)
    key = torch.randn((rows, 128), **options)
    q = torch.randn((b*t, 32, 128), **options)
    w = torch.randn((b*t, 32), **options)
    out = torch.empty((2, ((b*t+7)//8)*8, span//8), device="cuda")

    def invoke(tiled):
        rc = op(spec, q.data_ptr(), w.data_ptr(), key.data_ptr(), out[tiled].data_ptr(),
                tiled, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA status {rc}")

    def benchmark(tiled):
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(13)]
        marks[0].record()
        for mark in marks[1:]:
            invoke(tiled)
            mark.record()
        torch.cuda.synchronize()
        return statistics.median(a.elapsed_time(b) for a, b in zip(marks, marks[1:]))

    invoke(0)
    invoke(1)
    a, c = benchmark(0), benchmark(1)
    torch.testing.assert_close(out[0], out[1], rtol=0, atol=0)
    print(f"rows={b} steps={t} span={span} exact=True base_ms={a:.4f} tiled_ms={c:.4f} "
          f"speedup={a/c:.3f}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(9979)
    op = ct.CDLL(str(Path(sys.argv[1]).resolve())).compare_score
    op.argtypes = [Layout, P, P, P, P, I, P]
    op.restype = I
    for b, t in ((17, 5), (48, 5), (1, 2048), (2, 1024)):
        for span in (32768, 131072, 262144, 786432):
            run(op, b, t, span)
