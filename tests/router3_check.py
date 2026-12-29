"""B300 TP8: same-input gate projection + selection + route AllGather.

PYTHONPATH="$CLOUDSLLM_FI_LIB:." torchrun --standalone --nproc-per-node=8 \
    tests/router3_check.py model --bench
No MoE or model startup. Run the engine audit separately on real activations.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import statistics
import sys

import torch
import torch.distributed as dist

# Lab runner invokes the script via runpy; torchrun adds this path itself.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from router_check import weights
from tools.network_probe import C, rendezvous


def native(logits, bias):
    prob = logits.sigmoid_()
    ids = (prob + bias).topk(16).indices
    w = prob.gather(1, ids)
    return ids, w.div_(w.sum(1, True))


def fused_kernel():
    launch = ct.CDLL(C.__file__).cloudsllm_router3
    launch.argtypes = [ct.c_int] + [ct.c_void_p] * 5
    launch.restype = ct.c_int

    def run(logits, bias):
        m = logits.size(0)
        ids = torch.empty((m, 16), dtype=torch.int64, device=logits.device)
        w = torch.empty_like(ids, dtype=torch.float32)
        rc = launch(m, logits.data_ptr(), bias.data_ptr(), w.data_ptr(),
                    ids.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"cloudsllm_router3 cudaError_t={rc}")
        return ids, w

    return run


def compare(expected, result):
    ids, w = result
    a, b = expected
    return {"ids": int((ids != a).sum()),
            "weights": int((w.view(torch.int32) != b.view(torch.int32)).sum()),
            "nonfinite": int((~w.isfinite()).sum()),
            "max_abs": float((w - b).abs().max())}


def edge(fused):
    for m in (512, 1024):
        scores = torch.randn(m, 896, device="cuda")
        bias = torch.zeros(896, device="cuda")
        scores[:m//4].zero_()  # all tied; exact crowded-list fallback
        scores[m//4:m//2].round_()
        scores[-1, :15] = 20
        scores[-1, 15:18] = 10
        scores[-1, 18:] = -1
        got = fused(scores, bias)
        diff = compare(native(scores, bias), got)
        assert not any(diff.values()), diff


def bench(group, fns, expected):
    # Graph replay avoids Python launch gaps. Use the maximum per trial
    # across ranks and rotate method order to limit clock/order effects.
    graphs = []
    for fn in fns:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            out = fn()
        g.replay()
        diff = compare(expected, out)
        assert not any(diff.values()), diff
        graphs.append((g, out))
    marks = [[(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in graphs] for _ in range(12)]
    torch.cuda.synchronize()
    dist.barrier()
    for i, row in enumerate(marks):
        for j in range(len(graphs)):
            k = (i + (-j if i % 2 else j)) % len(graphs)
            begin, end = row[k]
            begin.record()
            for _ in range(8):
                graphs[k][0].replay()
            end.record()
    torch.cuda.synchronize()
    times = torch.tensor([[a.elapsed_time(b)*1000/8 for a,b in row]
                          for row in marks], device="cuda")
    us = group.gather(times).amax(0).cpu().tolist()
    return dict(us=us, medians_us=[statistics.median(col) for col in zip(*us)])


def fixture(x, gate, bias, rank, group, fused, timing):
    n = x.size(0)
    modes = [0, 1, 2] if n == 4096 else [0, 1]

    def call(mode, audit=False):
        parts = 8 if mode == 2 else 4
        m = n // parts
        start = rank % parts * m
        logits = x.narrow(0, start, m).float() @ gate.T
        if audit:
            raw = group.gather(logits).flatten(0, 1)[:n]
        ids, w = (fused if mode else native)(logits, bias)
        live = group.gather(torch.cat((ids.float(), w), 1)).flatten(0, 1)[:n]
        pair = live[:, :16].long().contiguous(), live[:, 16:].contiguous()
        return (raw, pair) if audit else pair

    raw, gold = call(0, True)
    differences = {}
    for mode in modes[1:]:
        new, actual = call(mode, True)
        diff = compare(gold, actual)
        diff["logits"] = int((new.view(torch.int32) != raw.view(torch.int32)).sum())
        differences[mode] = diff
        if any(diff.values()):
            raise AssertionError((n, mode, diff))
    report = dict(rows=n, modes=modes, differences=differences)
    if timing:
        report.update(bench(group, [lambda m=m: call(m) for m in modes], gold))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    group, rank = rendezvous()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        fused = fused_kernel()
        torch.manual_seed(77111)
        edge(fused)
        for layer in (1, 45, 92):
            raw, bias = weights(args.model, layer)
            assert raw.dtype == torch.bfloat16 and bias.dtype == torch.float32
            gate = raw.float()
            for seed in (8831, 125):
                torch.manual_seed(seed)
                for rows in (2048, 4096):
                    x = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16)
                    group.broadcast(x)
                    report = fixture(x, gate, bias, rank, group, fused, args.bench)
                    if not rank:
                        print(json.dumps(dict(layer=layer, seed=seed, **report)), flush=True)
        torch.cuda.synchronize()
        dist.barrier()
        if not rank:
            print("ROUTER3 fixtures=12 exact=1", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
