"""Opt-in MLA4 B1 2K/4K regression, single GPU. No SGLang or model.

Run beside mla4_check.py in the native engine environment. This process
emulates eight KV producers; it does not measure the real NVLS publication.
"""
import ctypes as ct
import json
import math
import os

import torch

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mla4_check import (BF, F8, GUARD, H, HP, I, K, Layout, Mla4, P, QK, SCRATCH,
                        V, bench, modules)

FLAGS = tuple("CLOUDSLLM_" + name for name in
              ("MLA4_SMALL", "WIDE4", "INDEX3", "LOCAL_KV4", "MLA4", "MLA4_PACK"))
CASES = [(0, 2048, 0), (0, 2048, 7), (0, 4096, 0), (31, 2048, 7),
         (33, 4096, 3), (32769, 2048, 3), (32769, 4096, 4),
         (524288-2048, 2048, 7), (524288-4096, 4096, 7)]


def checked(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError((fn.__name__, rc))


def select(lib, m, stop, stream, rng, device):
    n, stride = m.steps//8, m.span
    cols = torch.arange(K, device=device)[None, :]
    valid = cols < stop[:, None]
    if stride*8 == K:
        # Same chronological formula as dcp::enumerate, no scoring needed.
        return (cols%8*stride+cols//8).expand(n, K).masked_fill(~valid, -1)
    scores = torch.empty((8, n, stride), dtype=torch.float32, device=device)
    for peer in range(8):
        logical = peer + 8*torch.arange(stride, device=device)
        view = scores[peer]
        view.normal_(generator=rng)
        view[0].zero_()  # force the plateau/fallback case on long rows
        view.masked_fill_(logical[None, :] >= stop[:, None], -torch.inf)
    capacity = 65536*n
    size = max(capacity, lib.cloudsllm_select_workspace(n, stride))
    work = torch.empty(size, dtype=torch.uint8, device=device)
    ids = torch.empty((n, K), dtype=torch.long, device=device)
    stock = torch.empty_like(ids)
    checked(lib.index3_select, m, scores.data_ptr(), stock.data_ptr(), work.data_ptr(), size, stream)
    checked(lib.index4_select, m, scores.data_ptr(), ids.data_ptr(), work.data_ptr(), capacity, stream)
    assert torch.equal(stock, ids), (m.steps, m.rank, "PICK3 changed order")
    assert torch.equal(ids >= 0, valid) and (ids[~valid] == -1).all()
    assert (ids < stride*8).all() and ((ids//stride + (ids%stride)*8 < stop[:, None]) | ~valid).all()
    sorted_ids = ids.sort(dim=1).values
    assert ((sorted_ids[:, 1:] > sorted_ids[:, :-1]) | (sorted_ids[:, 1:] == -1)).all()
    sample = torch.tensor([0, n//2, n-1], device=device)
    logits = scores[:, sample].transpose(0, 1).reshape(3, -1)
    sel = ids[sample]
    chosen = logits.gather(1, sel.clamp_min(0)).masked_fill_(sel < 0, -torch.inf)
    assert torch.equal(chosen.sort(descending=True).values, logits.topk(K).values)
    return ids


def trial(lib, native, p, t, rank):
    n, cols = t//8, (p+t+63)//64
    stride = ((p+t+1023)//1024)*128
    rows = stride*8
    dev = torch.cuda.current_device()
    stream = torch.cuda.current_stream().cuda_stream
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    rng = torch.Generator(device="cuda").manual_seed(50561+p+t+rank)
    device = torch.device("cuda", dev)

    def normal(*shape):
        return torch.randn(shape, dtype=BF, device=device, generator=rng)

    prefix = torch.tensor([p], device=device, dtype=torch.int32)
    pages = torch.randperm(cols, dtype=torch.int32, device=device, generator=rng)

    def layout(peer):
        return Layout(pages.data_ptr(), prefix.data_ptr(), cols, 1, t, cols*8, stride, peer)

    m = layout(rank)
    stop = p+rank*n+1+torch.arange(n, device=device)
    ids = select(lib, m, stop, stream, rng, device)
    seq = stop.int().clamp_max_(K)
    ids32 = ids.int()
    mask = ids < 0
    assert torch.equal(mask.sum(dim=1), K-seq.long())
    raw = normal(8, cols*8, QK).to(F8).view(torch.uint8)
    panel = torch.full((8, stride, QK), 189, dtype=torch.uint8, device=device)
    nope, full = normal(H, n, 512).mul_(0.55), normal(n, H, 192).mul_(0.55)
    q8 = torch.empty((n, HP, QK), device=device, dtype=torch.uint8)
    counter = torch.zeros(n*HP, dtype=torch.int32, device=device)
    workspace = torch.empty(SCRATCH+GUARD, dtype=torch.uint8, device=device)
    workspace[SCRATCH:].fill_(173)
    out = torch.empty((n, HP, V), device=device, dtype=BF)
    call = Mla4(stream, q8.data_ptr(), panel.data_ptr(), ids32.data_ptr(), seq.data_ptr(),
                out.data_ptr(), workspace.data_ptr(), counter.data_ptr(), dev, sms, n, rows)
    pack_args = (nope.data_ptr(), full.data_ptr(), q8.data_ptr(), n, stream)
    if p == 0 and rank == 0:
        # Prove every required flag gates the small path even after a valid
        # invocation in this process. No work may be queued in these calls.
        for flag in FLAGS:
            os.environ[flag] = "0"
            try:
                assert lib.cloudsllm_mla4_pack(*pack_args) == 1, flag
                assert lib.dcp4_publish(m, raw[rank].data_ptr(), panel.data_ptr(),
                                        panel.numel(), 0, stream) == 1, flag
                assert native.cloudsllm_mla4(ct.byref(call)) == b"bad MLA4 shape", flag
            finally:
                os.environ[flag] = "1"
        for bad in (1, 5, 240):
            layout_bad = layout(rank)
            layout_bad.steps = bad
            assert lib.dcp4_publish(layout_bad, raw[rank].data_ptr(), panel.data_ptr(),
                                    panel.numel(), 0, stream) == 1
        multiple = layout(rank)
        multiple.batch = 2
        assert lib.dcp4_publish(multiple, raw[rank].data_ptr(), panel.data_ptr(),
                                panel.numel(), 0, stream) == 1
    for peer in range(8):
        checked(lib.dcp4_publish, layout(peer), raw[peer].data_ptr(), panel.data_ptr(),
                panel.numel(), 0, stream)
        count = (p+t+7-peer)//8
        col = torch.arange(count, device=device)
        assert torch.equal(panel[peer, :count], raw[peer, pages[col//8]*8+col%8])
        assert not panel[peer, count:].any()
    checked(lib.cloudsllm_mla4_pack, *pack_args)
    q = torch.cat((nope.transpose(0, 1), full[:, :, 128:]), dim=2)
    q_ref = torch.nn.functional.pad(q, (0, 0, 0, HP-H)).clamp_(-448, 448).to(F8)
    assert torch.equal(q_ref.view(torch.uint8), q8)
    selected = torch.empty((256, K, QK), device=device, dtype=BF)
    old = torch.empty((n, H, V), device=device, dtype=BF)

    def baseline():
        query = torch.cat((nope.transpose(0, 1), full[:, :, 128:]), dim=2)
        for i in range(0, n, 256):
            tile = slice(i, i+256)
            checked(lib.dcp4_gather, m, panel.data_ptr(), ids[i].data_ptr(), K, rank*n+i,
                    256, selected.data_ptr(), None, None, stream)
            logits = torch.bmm(query[tile], selected.transpose(1, 2))
            checked(lib.compact_softmax, logits.data_ptr(), mask[i].data_ptr(), 256, K, stream)
            torch.bmm(logits, selected[:, :, :V], out=old[tile])

    def launch():
        checked(native.cloudsllm_mla4, ct.byref(call))

    def fast():
        checked(lib.cloudsllm_mla4_pack, *pack_args)
        ids32.copy_(ids)
        torch.arange(n, out=seq)
        seq.add_(prefix).add_(rank*n+1).clamp_max_(K)
        counter.zero_()
        launch()

    baseline()
    fast()
    assert torch.equal(seq, stop.int().clamp_max_(K))
    assert torch.isfinite(old).all() and torch.isfinite(out).all()
    a, b = out[:, :H].float(), old.float()
    rel = torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b)
    cos = (a*b).sum()/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b))
    assert rel < 0.15 and cos > 0.99, (p, t, rank, rel, cos)
    info = dict(p=p, t=t, rank=rank, rows=rows, first_len=int(seq[0]), last_len=int(seq[-1]),
                selected="enum_formula" if rows == K else "PICK3+stock",
                q_exact=True, cos=cos.item(), rel_l2=rel.item(), local_bf16_us=bench(baseline),
                mla_pack_us=bench(fast), kernel_us=bench(launch))
    assert torch.equal(out[:, :H].float(), a)
    assert (workspace[SCRATCH:] == 173).all() and not counter.any()
    print("mla4_small_native", json.dumps(info), flush=True)
    return info, q_ref, panel, ids, stop, out


@torch.inference_mode()
def main():
    for flag in FLAGS:
        os.environ[flag] = "1"
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    lib, native = modules()
    lib.dcp4_publish.argtypes = [Layout, P, P, ct.c_size_t, I, P]
    lib.cloudsllm_mla4_pack.argtypes = [P, P, P, I, P]
    lib.cloudsllm_select_workspace.argtypes = [I, I]
    lib.cloudsllm_select_workspace.restype = ct.c_size_t
    lib.index3_select.argtypes = lib.index4_select.argtypes = [Layout, P, P, P, ct.c_size_t, P]
    with torch.cuda.stream(torch.cuda.Stream()):
        data = [trial(lib, native, *case) for case in CASES]
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
        scratch = torch.zeros(SCRATCH, dtype=torch.uint8, device="cuda")
        for info, q_ref, panel, ids, stop, out in data:
            oracle = trtllm_batch_decode_with_kv_cache_mla(
                query=q_ref[:, None], kv_cache=panel.view(F8).view(-1, 1, 64, QK),
                workspace_buffer=scratch, qk_nope_head_dim=128, kv_lora_rank=512,
                qk_rope_head_dim=64, block_tables=ids[:, None].int(),
                seq_lens=stop.int().clamp_max_(K), max_seq_len=info["rows"],
                sparse_mla_top_k=K, bmm1_scale=1/math.sqrt(192),
                backend="trtllm-gen", enable_pdl=True)
            diff = (out[:, :H].view(torch.int16) != oracle[:, 0, :H].view(torch.int16)).sum().item()
            print("mla4_small_reference", json.dumps(dict(**info, bit_mismatch=diff)), flush=True)
            assert diff == 0, (info, diff)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
