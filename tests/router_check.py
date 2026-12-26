"""Compare BF16-input, FP32-output routing against FP32 on three real gates."""
import argparse
from pathlib import Path
import statistics

import torch

from tools.weight_map import read_header


def weights(model, layer):
    path = model / f"model-{layer+1:05d}-of-000096.safetensors"
    data = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
    header = {k: (dtype, shape, offset, length)
              for k, dtype, shape, offset, length in read_header(path)}

    def get(key):
        name = f"language_model.model.layers.{layer}.block_sparse_moe.gate.{key}"
        dtype, shape, offset, length = header[name]
        t = {"F32": torch.float32, "BF16": torch.bfloat16}[dtype]
        return data[offset:offset+length].view(t).reshape(shape).cuda()

    gate, bias = get("weight"), get("e_score_correction_bias")
    assert gate.shape == (896, 7168) and bias.shape == (896,)
    return gate, bias


def bench(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
    marks[0].record()
    for mark in marks[1:]:
        for _ in range(10):
            graph.replay()
        mark.record()
    torch.cuda.synchronize()
    assert all(torch.isfinite(x).all() for x in out)
    return statistics.median(a.elapsed_time(b)*100 for a, b in zip(marks, marks[1:]))


def run(gate, bias, tokens, layer):
    x = torch.randn(tokens, 7168, device="cuda", dtype=torch.bfloat16)
    f32 = gate.float()

    def select(logits):
        p = logits.sigmoid_()
        ids = (p+bias).topk(16).indices
        weight = p.gather(1, ids)
        return ids, weight.div_(weight.sum(1, True)), p

    def reference():
        return select(x.float() @ f32.T)

    def candidate():
        return select(torch.mm(x, gate.T, out_dtype=torch.float32))

    a, _, p = reference()
    b, _, q = candidate()
    assert q.dtype == torch.float32 and torch.isfinite(q).all()
    match = (a.sort(-1).values == b.sort(-1).values).all(-1)
    error = (p-q).abs().max().item()
    mismatches = tokens-match.sum().item()
    print(f"layer={layer} tokens={tokens} different_sets={mismatches} max_prob_error={error:.4g} "
          f"fp32_us={bench(reference):.3f} tc_us={bench(candidate):.3f}", flush=True)
    torch.testing.assert_close(p, q, rtol=2e-5, atol=1e-5)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("model", type=Path)
    args = args.parse_args()
    torch.manual_seed(8831)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for i in (1, 45, 92):
            w, correction = weights(args.model, i)
            for n in (5, 48, 240, 2048, 4096):
                run(w, correction, n, i)
