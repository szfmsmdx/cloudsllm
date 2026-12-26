"""TP8 differential test for four-way FP32 gate sharding. Requires local weights."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import torch.distributed as dist

from router_check import weights


def select(x, gate, bias):
    prob = (x.float() @ gate.T).sigmoid_()
    ids = (prob + bias).topk(16).indices
    mixing = prob.gather(1, ids)
    return ids, mixing.div_(mixing.sum(1, True)), prob


def sharded(x, gate, bias, rank, group, audit=False):
    n = x.shape[0]
    if n not in (2048, 4096):
        raise ValueError("Unqualified gate shape")
    count = n // 4
    local = x.narrow(0, (rank % 4) * count, count)
    ids, mixing, prob = select(local, gate, bias)
    routes = group.gather(torch.cat((ids.float(), mixing), 1)).flatten(0, 1)
    live = routes[:n]
    result = live[:, :16].long().contiguous(), live[:, 16:].contiguous()
    if audit:
        # The service never communicates the full probability matrix.
        all_prob = group.gather(prob).flatten(0, 1)
        return result, routes, all_prob
    return result


def compare(gold, result, routes, prob):
    ids, mixing, reference = gold
    n = ids.shape[0]
    for half in (0, n):
        part = routes[half:half+n]
        torch.testing.assert_close(part[:, :16], ids.float(), rtol=0, atol=0)
        # Preserve the original router tolerance and additionally require
        # identical FP32 bits for the fixed qualification fixtures.
        for expected, actual in ((reference, prob[half:half+n]), (mixing, part[:, 16:])):
            torch.testing.assert_close(expected, actual, rtol=2e-5, atol=1e-5)
            if not torch.isfinite(actual).all() or not torch.equal(
                    expected.view(torch.int32), actual.view(torch.int32)):
                raise AssertionError("Gate probabilities or mixing weights changed")
    for expected, actual in zip(gold[:2], result):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def benchmark(fn, expected, group):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()
    graph.replay()
    torch.cuda.synchronize()
    for wanted, got in zip(expected, output):
        torch.testing.assert_close(wanted, got, rtol=0, atol=0)
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    dist.barrier()
    marks[0].record()
    for mark in marks[1:]:
        for _ in range(10):
            graph.replay()
        mark.record()
    torch.cuda.synchronize()
    us = statistics.median(a.elapsed_time(b)*100 for a, b in zip(marks, marks[1:]))
    return group.gather(torch.tensor([us], device="cuda")).max().item()


def main():
    from tools.network_probe import rendezvous

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    group, rank = rendezvous()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for seed in (8831, 125):
            torch.manual_seed(seed)
            for layer in (1, 45, 92):
                raw, bias = weights(args.model, layer)
                if raw.dtype != torch.bfloat16 or bias.dtype != torch.float32:
                    raise TypeError("Expected BF16 gate weights and FP32 bias")
                gate = raw.float()
                # Consume the original router_check.py random sequence.
                for n in (5, 48, 240, 2048, 4096):
                    x = torch.randn(n, 7168, device="cuda", dtype=torch.bfloat16)
                    group.broadcast(x)
                    if n < 2048:
                        continue
                    gold = select(x, gate, bias)
                    result, routes, prob = sharded(x, gate, bias, rank, group, audit=True)
                    compare(gold, result, routes, prob)
                    record = dict(seed=seed, layer=layer, rows=n, exact=True)
                    if args.bench:
                        record["fp32_us"] = benchmark(lambda: select(x, gate, bias)[:2], gold[:2], group)
                        record["rows4_us"] = benchmark(
                            lambda: sharded(x, gate, bias, rank, group), result, group)
                    dist.barrier()
                    if not rank:
                        print(json.dumps(record), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
