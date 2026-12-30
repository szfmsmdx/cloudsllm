"""No weights: simulate all eight DCP senders and receivers on one GPU.

python3 -B tests/stripe7_check.py build/gpu/flashinfer [--case 4] [--bench]
Under LOCAL_RANK=0..7 each GPU independently runs one shape. This checks
the real CUDA entry points, not NVLink or the full verification step.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcp_check import Layout, I, P
from select_check import Peers


def link(build):
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp)/"stripe7.so")
        subprocess.run(["g++", "-std=c++20", "-fPIC", "-shared", "-Iinclude",
                        "-I"+str(cuda/"include"), "tests/stripe7_driver.cpp",
                        str(build/"dcp.o"), str(build/"select.o"),
                        "-L"+str(cuda/"lib64"), "-lcudart", "-o", path], check=True)
        lib = ct.CDLL(path)
    lib.test7_score.argtypes = [Layout, I, P, P, P, P, P]
    lib.test7_push.argtypes = [Layout, I, P, Peers, P]
    lib.test7_select.argtypes = [Layout, I, P, I, P, P, ct.c_size_t, P]
    lib.test7_gather.argtypes = [Layout, I, Peers, P, I, P, P]
    lib.cloudsllm_select_workspace.argtypes = [I, I]
    lib.cloudsllm_select_workspace.restype = ct.c_size_t
    return lib


def run(fn, *args, want=0):
    rc = fn(*args)
    if rc != want:
        raise RuntimeError((fn.__name__, rc, want))


def peers(tensor):
    return Peers((P*8)(*(t.data_ptr() for t in tensor)))


def cases():
    tails = [0, 60, 63, 64, 102, 2043, 2044, 2048, 4092, 8192]
    yield tails[:7] + [107], 2049
    yield tails[:8] + [65531], 65536
    yield tails*3 + [327680], 327685
    yield [102]*17 + [720896] + [107]*19, 720901
    yield [720896] + [8192]*39, 720901
    yield [102, 720896, 524288] + [2044]*38, 786432
    yield [8192]*42 + [1048571], 1048576
    # All histories are shorter than the graph's original span bucket.
    yield (tails*5)[:48], 786432


def exact(x, y, tag):
    if not torch.equal(x, y):
        raise AssertionError((tag, tuple(x.shape), tuple(y.shape), int((x != y).sum())))


def guarded(shape, dtype, sentinel):
    count = 1
    for size in shape:
        count *= size
    buf = torch.full((count+128,), sentinel, dtype=dtype, device="cuda")
    def check():
        if not bool((buf[:64] == sentinel).all() & (buf[-64:] == sentinel).all()):
            raise AssertionError(("guard modified", shape, dtype))
    return buf[64:-64].view(shape), check


def measure(fns):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    times = {k: [] for k in fns}
    for i in range(14):
        order = list(fns)[::1 if i%2 else -1]
        for j, key in enumerate(order):
            events[j].record()
            for _ in range(5):
                fns[key]()
        events[-1].record()
        events[-1].synchronize()
        if i >= 2:
            for j, key in enumerate(order):
                times[key].append(events[j].elapsed_time(events[j+1])*200)
    return {k: median(v) for k, v in times.items()}


def check(lib, case, past, span, bench):
    assert max(past)+5 <= span <= 1048576
    b, rows = len(past), len(past)*5
    n, cols = (rows+7)//8, (span+63)//64
    stride = cols*8
    stream = torch.cuda.current_stream().cuda_stream
    torch.cuda.manual_seed(780012+case)
    # No physical mapping for a free tail page. An accidental read traps.
    sizes = [(p+5+63)//64 for p in past]
    physical = sum(sizes)*8
    pages = torch.full((b, cols), -1, dtype=torch.int32, device="cuda")
    order = torch.randperm(sum(sizes), dtype=torch.int32, device="cuda")
    off = 0
    for i, width in enumerate(sizes):
        pages[i, :width] = order[off:off+width]
        off += width
    lengths = torch.tensor(past, device="cuda", dtype=torch.int32)
    maps = [Layout(pages.data_ptr(), lengths.data_ptr(), cols, b, 5, physical, stride, r)
            for r in range(8)]
    q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)
    w[::5].zero_()  # exact ties, including the long row
    index = torch.randn(8, physical, 128, device="cuda", dtype=torch.bfloat16)
    cache = torch.randint(0, 126, (8, physical, 576), device="cuda", dtype=torch.uint8)
    banks = peers(cache)
    guards = []
    def alloc(shape, dtype, sentinel):
        x, verify = guarded(shape, dtype, sentinel)
        guards.append(verify)
        return x

    scores = [alloc((8*n, stride), torch.float32, 123456.) for _ in range(2)]
    inbox = {(s, t): alloc((8, 8, n, stride), torch.float32, -123456.)
             for s in (0, 1) for t in (0, 1)}
    ends = [p+j+1 for p in past for j in range(5)] + [0]*(8*n-rows)
    limits = [max(256, ((end+63)//64)*8) for end in ends]
    widths = [min(stride, ((limits[i//5*5+4]+127)//128)*128) if i < rows else 256
              for i in range(8*n)]
    col = torch.arange(stride, device="cuda")
    unfilled = col >= torch.tensor(widths, device="cuda")[:, None]
    unsent = col >= torch.tensor(limits, device="cuda")[:, None]
    def score(sender, trim):
        run(lib.test7_score, maps[sender], trim, q.data_ptr(), w.data_ptr(),
            index[sender].data_ptr(), scores[trim].data_ptr(), stream)

    for sender in range(8):
        for trim in (0, 1):
            score(sender, trim)
        expected = scores[0].masked_fill(unfilled, 123456.)
        exact(scores[1].view(torch.int32), expected.view(torch.int32), "trim boundary")
        expected = scores[0].masked_fill(unsent, -123456.)
        for (stripe, trim), dst in inbox.items():
            run(lib.test7_push, maps[sender], stripe, scores[trim].data_ptr(), peers(dst), stream)
            received = dst[:, sender]
            if stripe:
                received = received.transpose(0, 1)
            exact(received.reshape_as(expected).view(torch.int32), expected.view(torch.int32), "push")

    size = lib.cloudsllm_select_workspace(n, stride)
    work = alloc((size,), torch.uint8, 77)
    ids = alloc((8, n, 2048), torch.int64, -7)
    kv = alloc((8, n, 2048, 576), torch.bfloat16, -5)
    def select(rank, stripe, trim):
        run(lib.test7_select, maps[rank], stripe, inbox[stripe, trim][rank].data_ptr(),
            n, ids[rank].data_ptr(), work.data_ptr(), size, stream)

    for stripe, trim in inbox:
        ids.fill_(-7)
        kv.fill_(-5)
        for rank in range(8):
            select(rank, stripe, trim)
            run(lib.test7_gather, maps[rank], stripe, banks, ids[rank].data_ptr(),
                n, kv[rank].data_ptr(), stream)
        def restore(v):
            return (v.transpose(0, 1) if stripe else v).flatten(0, 1)
        got, values = restore(ids), restore(kv).view(torch.int16)
        if not stripe and not trim:
            ref, output = got.clone(), values.clone()
            assert (ref >= -1).all() and (ref < stride*8).all()
            exact((ref >= 0).sum(1), torch.tensor(ends, device="cuda").clamp_max(2048), "valid")
        else:
            exact(got, ref, "ordered IDs")
            exact(values, output, "expanded BF16 KV")

    # Reject shape mismatches before writing scores or reading any inbox.
    bad = Layout(pages.data_ptr(), lengths.data_ptr(), cols, b, 4, physical, stride, 0)
    run(lib.test7_score, bad, 1, q.data_ptr(), w.data_ptr(), index.data_ptr(),
        scores[1].data_ptr(), stream, want=1)
    run(lib.test7_push, bad, 1, scores[1].data_ptr(), peers(inbox[1,1]), stream, want=1)
    run(lib.test7_select, bad, 1, inbox[1,1].data_ptr(), n, ids.data_ptr(),
        work.data_ptr(), size, stream, want=1)
    run(lib.test7_gather, bad, 1, banks, ids.data_ptr(), n, kv.data_ptr(), stream, want=1)
    load = [[sum(limits[r::8] if s else limits[r*n:(r+1)*n])*8 for r in range(8)] for s in (0, 1)]
    stats = dict(case=case, batch=b, span=span, score_bytes=(8*n*stride*4, sum(widths)*4),
                 query_scores_per_rank=load, compared_ids=8*n*2048, all_four_exact=True)
    if bench:
        hot = [x.index(max(x)) for x in load]
        stats["sample_us"] = {**measure({"score": lambda: score(0, 0), "trim": lambda: score(0, 1)}),
                              **measure({"radix": lambda: select(hot[0], 0, 0),
                                         "stripe": lambda: select(hot[1], 1, 1)})}
    for verify in guards:
        verify()
    print("STRIPE7", json.dumps(stats), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("--case", type=int, nargs="+", choices=range(8))
    p.add_argument("--bench", action="store_true", help="one sender and the heaviest owner per mapping")
    args = p.parse_args()
    chosen = args.case or ([int(os.environ["LOCAL_RANK"])] if "LOCAL_RANK" in os.environ else range(8))
    if not set(chosen) <= set(range(8)):
        p.error("requires a rank in 0..7")
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    lib = link(args.build)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for i, (history, span) in enumerate(cases()):
            if i in chosen:
                check(lib, i, history, span, args.bench)


if __name__ == "__main__":
    main()
