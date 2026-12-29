"""Single-GPU sparse MLA regression; no model or SGLang runtime.

Use the same CLOUDSLLM_FI_PACKAGE and CLOUDSLLM_FI_LIB as the native engine.
Check the native loader before importing FlashInfer's Python reference.
"""
import ctypes as ct
import json
import math
import os
from pathlib import Path
from statistics import median

import torch

P, I = ct.c_void_p, ct.c_int
BF, F8 = torch.bfloat16, torch.float8_e4m3fn
H, HP, QK, V, K = 96, 128, 576, 512, 2048
SCRATCH, GUARD = 256 << 20, 2 << 20
CASES = [(0, 8192, 0), (31, 16384, 0), (32768, 8192, 4),
         (32768, 16384, 4), (524288-16384, 16384, 7)]


class Layout(ct.Structure):
    _fields_ = [("pages", P), ("lengths", P)] + [(name, I) for name in
                ("columns", "batch", "steps", "rows", "span", "rank")]


class Mla4(ct.Structure):
    _fields_ = [(name, P) for name in ("stream", "q", "kv", "ids", "lengths",
                "out", "workspace", "counter")] + [(name, I) for name in
                ("device", "sms", "n", "rows")]


def modules():
    folder = Path(os.environ["CLOUDSLLM_FI_LIB"])
    ct.CDLL("libcuda.so.1", mode=ct.RTLD_GLOBAL)
    engine = ct.CDLL(str(folder / "_cloudsllm.so"))
    engine.dcp4_gather.argtypes = [Layout, P, P, I, I, I, P, P, P, P]
    engine.compact_softmax.argtypes = [P, P, I, I, P]
    native = ct.CDLL(str(folder / "mla4.so"), mode=ct.RTLD_GLOBAL)
    native.cloudsllm_mla4.argtypes = [ct.POINTER(Mla4)]
    native.cloudsllm_mla4.restype = ct.c_char_p
    return engine, native


def bench(fn):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for _ in range(7):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(1000 * start.elapsed_time(end))
    return round(median(times[2:]), 3)


def case(engine, native, p, steps, rank):
    dev = torch.cuda.current_device()
    stream = torch.cuda.current_stream().cuda_stream
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    n, rows = steps // 8, ((p+steps+1023)//1024)*1024
    stride, first = rows // 8, rank * n
    rng = torch.Generator(device="cuda").manual_seed(p + steps + rank)
    args = {"device": "cuda"}

    def random(*shape):
        return torch.randn(shape, generator=rng, dtype=BF, **args)

    prefix = torch.tensor([p], dtype=torch.int32, **args)
    m = Layout(None, prefix.data_ptr(), rows//64, 1, steps, stride, stride, rank)
    row = torch.arange(n, **args)[:, None]
    stop = p + first + row + 1
    lengths = stop.clamp_max(K)
    j = torch.arange(K, **args)[None, :]
    # Distinct keys across the causal range, scattered across all owners.
    pos = stop - 1 - ((j + row*109) % lengths) * stop // lengths
    ids = (pos%8 * stride + pos//8).masked_fill_(j >= lengths, -1)
    mask = ids < 0
    q = random(n, H, QK).mul_(0.55)
    panel = random(rows//64, 1, 64, QK).to(F8)
    selected = torch.empty((256, K, QK), dtype=BF, **args)
    old = torch.empty((n, H, V), dtype=BF, **args)
    out = torch.empty((n, HP, V), dtype=BF, **args)
    workspace = torch.empty(SCRATCH + GUARD, dtype=torch.uint8, **args)
    workspace[SCRATCH:].fill_(173)
    counter = torch.zeros(n*HP, dtype=torch.int32, **args)
    padded = torch.empty((n, HP, QK), dtype=torch.uint8, **args)
    seq = torch.empty(n, dtype=torch.int32, **args)
    ids32 = torch.empty_like(ids, dtype=torch.int32)
    call = Mla4(stream, padded.data_ptr(), panel.data_ptr(), ids32.data_ptr(),
                seq.data_ptr(), out.data_ptr(), workspace.data_ptr(), counter.data_ptr(),
                dev, sms, n, rows)

    def baseline():
        for i in range(0, n, 256):
            tile = slice(i, i+256)
            rc = engine.dcp4_gather(m, panel.data_ptr(), ids[i].data_ptr(), K,
                                    first+i, 256, selected.data_ptr(), None, None, stream)
            if rc:
                raise RuntimeError(("dcp4_gather", rc))
            logits = torch.bmm(q[tile], selected.transpose(1, 2))
            rc = engine.compact_softmax(logits.data_ptr(), mask[i].data_ptr(), 256, K, stream)
            if rc:
                raise RuntimeError(("compact_softmax", rc))
            torch.bmm(logits, selected[:, :, :V], out=old[tile])

    def launch():
        err = native.cloudsllm_mla4(ct.byref(call))
        if err:
            raise RuntimeError(err.decode())

    def fast():
        padded.zero_().view(F8)[:, :H].copy_(q.clamp(-448., 448.))
        ids32.copy_(ids)
        torch.arange(n, out=seq)
        seq.add_(prefix).add_(first+1).clamp_max_(K)
        counter.zero_()
        launch()

    fast()
    baseline()
    assert torch.equal(seq, lengths[:, 0].int())
    assert torch.isfinite(out).all() and torch.isfinite(old).all()
    new = out[:, :H].float()
    ref = old.float()
    rel = torch.linalg.vector_norm(new-ref)/torch.linalg.vector_norm(ref)
    cos = (new*ref).sum()/(torch.linalg.vector_norm(new)*torch.linalg.vector_norm(ref))
    assert rel < 0.15 and cos > 0.99, (p, steps, rank, rel, cos)
    # Repeat on the current non-default stream; check scratch guard after reuse.
    base_us = bench(baseline)
    mla_us = bench(fast)
    kernel_us = bench(launch)
    assert (workspace[SCRATCH:] == 173).all() and not counter.any()
    assert torch.equal(out[:, :H].float(), new)
    report = dict(prefix=p, steps=steps, rank=rank, n=n, padded=rows, context_cos=cos.item(),
                  context_rel_l2=rel.item(), baseline_us=base_us, mla4_us=mla_us,
                  kernel_us=kernel_us, speedup=round(base_us/mla_us, 3))
    print("mla4_native", json.dumps(report), flush=True)
    return report, q, panel, ids, lengths, out


@torch.inference_mode()
def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    engine, native = modules()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = [case(engine, native, *cfg) for cfg in CASES]
        # Independent wrapper ABI, freshly built query and metadata. Keep this
        # after all native calls so it cannot prime the native cubin loader.
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
        scratch = torch.zeros(SCRATCH, dtype=torch.uint8, device="cuda")
        for report, q, kv, ids, lengths, out in data:
            q_ref = torch.nn.functional.pad(q, (0, 0, 0, HP-H)).to(F8)
            oracle = trtllm_batch_decode_with_kv_cache_mla(
                query=q_ref[:, None], kv_cache=kv, workspace_buffer=scratch,
                qk_nope_head_dim=128, kv_lora_rank=512, qk_rope_head_dim=64,
                block_tables=ids[:, None].int(), seq_lens=lengths[:, 0].int(),
                max_seq_len=report["padded"], sparse_mla_top_k=K,
                bmm1_scale=1/math.sqrt(192), backend="trtllm-gen", enable_pdl=True)
            expected = oracle[:, 0, :H].view(torch.int16)
            diff = (out[:, :H].view(torch.int16) != expected).sum().item()
            print("mla4_reference", json.dumps(dict(**report, bf16_bit_mismatch=diff)), flush=True)
            assert not diff, (report, diff)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
