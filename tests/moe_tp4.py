"""Compare one local EP2 x TP4 shard with explicitly unpacked Kimi weights."""

import argparse
import ctypes as ct
import json
import mmap
from pathlib import Path

import torch


def unpack(packed, scales):
    codes = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                          -0., -.5, -1., -1.5, -2., -3., -4., -6.], device="cuda")
    nibbles = torch.stack([packed & 15, packed >> 4], dim=-1)
    values = codes[nibbles.long()].reshape(*scales.shape, 32)
    return torch.ldexp(values, scales.int().unsqueeze(-1) - 127).flatten(1)


@torch.no_grad()
def compare(model_dir, library, tokens, rank, layer=1, quick=False):
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    lib = ct.CDLL(str(library.resolve()))
    lib.moe_scratch_bytes.restype = ct.c_size_t
    lib.moe_wide_bytes.restype = ct.c_size_t
    lib.moe_tp4.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    lib.moe_wide.argtypes = lib.moe_tp4.argtypes
    lib.moe_tiled.argtypes = lib.moe_tp4.argtypes
    lib.moe_panel.argtypes = lib.moe_tp4.argtypes
    lib.moe_prepare.argtypes = [ct.c_void_p] * 4
    plan = torch.empty(lib.moe_scratch_bytes(), dtype=torch.uint8, device="cuda")
    wide = torch.empty(lib.moe_wide_bytes(), dtype=torch.uint8, device="cuda")
    prefix = f"language_model.model.layers.{layer}.block_sparse_moe."
    with (model_dir / f"model-{layer + 1:05d}-of-000096.safetensors").open("rb") as shard:
        size = int.from_bytes(shard.read(8), "little")
        header = json.loads(shard.read(size))
        data = mmap.mmap(shard.fileno(), 0, access=mmap.ACCESS_COPY)

    def load(suffix):
        entry = header[prefix + suffix]
        start, end = entry["data_offsets"]
        dtype = {"U8": torch.uint8, "F32": torch.float32, "BF16": torch.bfloat16}[entry["dtype"]]
        buf = memoryview(data)[8 + size + start:8 + size + end]
        return torch.frombuffer(buf, dtype=dtype).view(entry["shape"])

    # Real router parameters, synthetic hidden states. Selection uses bias,
    # while the mixing weights are gathered from the uncorrected sigmoid.
    x = torch.randn((tokens, 7168), device="cuda", dtype=torch.bfloat16)
    scores = torch.sigmoid(x.float() @ load("gate.weight").cuda().float().T)
    ids = (scores + load("gate.e_score_correction_bias").cuda()).topk(16).indices
    mixing = scores.gather(1, ids)
    mixing /= mixing.sum(1, keepdim=True)
    # The latent RMSNorm runs after summing the eight ranks' partial outputs.
    latent = (x @ load("routed_expert_down_proj.weight").cuda().T).contiguous()
    base, tp = (rank // 4) * 448, rank % 4
    ids = torch.where((ids >= base) & (ids < base + 448), ids - base, -1).int()
    active = ids[ids >= 0].unique().tolist()
    if not active:
        raise ValueError("No local routes")
    packed = torch.zeros((448, 3, 768 * 3584 // 2), dtype=torch.uint8, device="cuda")
    scales = torch.zeros((448, 3, 768 * 3584 // 32), dtype=torch.uint8, device="cuda")
    reference = torch.zeros((tokens, 3584), device="cuda")
    for e in active:
        rows, cols = (ids == e).nonzero(as_tuple=True)
        matrices = []
        for i in range(3):
            name = f"experts.{base + e}.w{i + 1}.weight_"
            axis = 1 if i == 1 else 0
            w = load(name + "packed").chunk(4, axis)[tp].contiguous()
            s = load(name + "scale").chunk(4, axis)[tp].contiguous()
            packed[e, i].copy_(w.view(-1))
            scales[e, i].copy_(s.view(-1))
            matrices.append(unpack(packed[e, i].view(w.shape), scales[e, i].view(s.shape)))
        w1, w2, w3 = matrices
        h = latent[rows].float()
        gate, up = h @ w1.T, h @ w3.T
        act = (100 * torch.tanh(gate / 4) * torch.sigmoid(gate) * torch.tanh(up / 25)).bfloat16()
        reference[rows] += (act.float() @ w2.T) * mixing[rows, cols, None]

    middle = torch.empty((tokens, 16, 768), dtype=torch.bfloat16, device="cuda")
    partial = torch.full((tokens, 16, 3584), float("nan"), device="cuda")
    out = torch.empty_like(reference)
    ptrs = [packed, scales, latent, ids, mixing, None, middle, partial, out]
    args = (ct.c_void_p * len(ptrs))(*(v.data_ptr() if v is not None else 0 for v in ptrs))
    stream = torch.cuda.current_stream().cuda_stream
    tiled, tiled_scales = torch.empty_like(packed), torch.empty_like(scales)
    converted = (ct.c_void_p * len(ptrs))(*args)
    converted[0], converted[1] = tiled.data_ptr(), tiled_scales.data_ptr()
    rc = lib.moe_prepare(args, tiled.data_ptr(), tiled_scales.data_ptr(), stream)
    if rc:
        raise RuntimeError(f"MoE repack failed with CUDA error {rc}")
    counts = torch.bincount(ids[ids >= 0].long()).tolist()
    tiles = [sum((n + width - 1) // width for n in counts) for width in (8, 32, 64)]
    print(f"layer={layer} rank={rank} tokens={tokens} local_routes={sum(counts)} "
          f"active={len(active)} max_hits={max(counts)} tiles8_32_64={tiles}")
    baseline = None
    iterations = 5 if quick else 20
    modes = [("vector", None, lib.moe_tp4), ("mma", plan.data_ptr(), lib.moe_tp4),
             ("wide", wide.data_ptr(), lib.moe_wide), ("tiled", wide.data_ptr(), lib.moe_tiled),
             ("panel", wide.data_ptr(), lib.moe_panel)]
    for mode, workspace, kernel in modes[2 if quick else 0:]:
        def run():
            rc = kernel(converted if mode in ("tiled", "panel") else args, tokens, workspace, stream)
            if rc:
                raise RuntimeError(f"CUDA error {rc}")

        middle.fill_(float("nan"))
        partial.fill_(float("nan"))
        out.fill_(float("nan"))
        run()
        diff = out - reference
        rel = (diff.norm() / reference.norm()).item()
        peak = diff.abs().amax().item()
        if not rel < .001:
            raise ValueError(f"{mode} failed for {tokens} tokens, relative L2={rel}, max_abs={peak}")
        if mode in ("wide", "tiled", "panel") and baseline is not None:
            torch.testing.assert_close(out, baseline, rtol=0, atol=0)
        if mode in ("mma", "wide"):
            baseline = out.clone()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(iterations):
            run()
        end.record()
        end.synchronize()
        print(f"{mode} rank={rank} tokens={tokens} experts={len(active)} rel_l2={rel:.6g} "
              f"max_abs={peak:.6g} mean_ms={begin.elapsed_time(end) / iterations:.5f}")
        saved = ids.clone()
        ids.fill_(-1)
        run()
        if torch.count_nonzero(out).item():
            raise ValueError(f"{mode} read stale local partials when all routes were remote")
        ids.copy_(saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--tokens", type=int, default=5, metavar="1..2048")
    parser.add_argument("--rank", type=int, default=0, choices=range(8))
    parser.add_argument("--layer", type=int, default=1, metavar="1..92")
    parser.add_argument("--quick", action="store_true", help="Compare wide, tiled and panel over five iterations")
    args = parser.parse_args()
    if not 1 <= args.tokens <= 2048:
        parser.error("Expected 1..2048 tokens")
    if not 1 <= args.layer <= 92:
        parser.error("Expected layer 1..92")
    compare(args.model_dir, args.library, args.tokens, args.rank, args.layer, args.quick)
