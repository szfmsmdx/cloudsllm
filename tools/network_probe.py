"""Eight-rank forward, rollback and fixed-shape microbench. No AgentX score."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist
import _cloudsllm as C


def _arena_mib():
    # A rank that takes a different branch can strand its peers in a native
    # collective. Agree on modes over CPU Gloo before NCCL, KDA, or NVLS.
    # Keep paths, the rest of the environment and rank-local logging private.
    flags = (
        "PEER_MIB", "KDA3", "MIX3", "TAIL3", "WIDE4", "REDUCE4", "SHARED5", "PIPE6", "FI_BASELINE6",
        "FRONT6", "FRONT6_AUDIT",
        "INDEX3", "INDEX3_NCCL", "INDEX3_AUDIT", "PICK3", "PICK3_AUDIT",
        "SCORE5", "SCORE5_AUDIT", "LOCAL_KV4", "LOCAL_KV4_AUDIT", "KV6", "KV6_AUDIT",
        "MLA4", "MLA4_SMALL", "MLA4_PACK", "MLA4_AUDIT",
        "TENSOR_GATE", "ROUTER3", "ROUTER3_AUDIT", "GATE4", "GATE4_AUDIT",
        "ROUTER7", "ROUTER7_AUDIT", "DECODE7", "DECODE7_AUDIT", "POST7", "ENTRY7",
        "STRIPE7", "TRIM7", "HIGH_GRAPH7", "GATE7", "ROUTER_TC7",
        "LATENT4", "LATENT4_AUDIT", "MX3", "MX3_SHADOW", "MX7",
        "TILED_INDEX", "RADIX_TOPK", "PUSH_SCORES", "RADIX_TOPP", "STABLE_CDF",
    )
    modes = {key: os.getenv("CLOUDSLLM_" + key, "0") for key in flags}
    for key in ("DSA", "MOE_LAYOUT", "LATENT4_IMPL", "FI_PRECISION", "FI_ROUTE",
                "FI_REDUCTION", "FI_CAP", "FI_WIDE_CAP", "FI_PDL"):
        modes[key] = os.getenv("CLOUDSLLM_" + key)
    peers = [None] * 8
    dist.all_gather_object(peers, modes)
    mismatch = ["CLOUDSLLM_" + key for key in modes
                if any(peer[key] != modes[key] for peer in peers)]
    if mismatch:
        raise ValueError("Inconsistent TP8 modes: " + ", ".join(mismatch))

    wide = modes["WIDE4"] == "1"
    index = modes["INDEX3"] == "1" and modes["INDEX3_NCCL"] != "1"
    local_kv = wide and modes["LOCAL_KV4"] == "1"
    required = modes["TAIL3"] == "1" or index or local_kv
    if required or modes["DECODE7"] == "1" or modes["GATE7"] == "1":
        return (560 if wide else 140), required
    return 0, False


def rendezvous():
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 8 or int(os.environ["RANK"]) != rank:
        raise ValueError("Expected 8 local torchrun ranks")
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    data_mib, required = _arena_mib()
    if os.getenv("CLOUDSLLM_KDA3") == "2":
        if __package__:
            from . import kda_init3
        else:
            import kda_init3
        kda_init3.initialize(C.__file__)
    # Use CPU rendezvous only. All model communication goes through the native group.
    key = torch.tensor(list(C.unique_id()), dtype=torch.uint8) if not rank else torch.empty(128, dtype=torch.uint8)
    dist.broadcast(key, src=0)
    group = C.Parallel(bytes(key.tolist()), rank)
    if data_mib:
        from torch._C._distributed_c10d import _SymmetricMemory
        # Set up the NVLS alias once, outside graph capture. All kernels and
        # runtime barriers are native; no c10d collectives on the model path.
        device = torch.device("cuda", rank)
        sym = _SymmetricMemory.empty_strided_p2p(
            ((data_mib+2) << 19,), [1], torch.bfloat16, device, dist.group.WORLD.group_name)
        handle = _SymmetricMemory.rendezvous(sym)
        ready = bool(handle and handle.multicast_ptr and handle.world_size == 8)
        sym[data_mib << 19:].zero_()
        torch.cuda.synchronize()
        # This replaces the post-zero barrier. Every rank must see a usable
        # multicast alias before any rank can attach or launch a kernel.
        count = torch.tensor(int(ready), dtype=torch.int32, device="cpu")
        dist.all_reduce(count)
        if count.item() != 8:
            if not required:  # Decode-only optimization; every rank can use the original reduce.
                return group, rank
            raise RuntimeError("TP8 requires NVLS multicast support on every rank")
        group.attach_tail3(sym, handle.multicast_ptr, handle)
    return group, rank


def report(rank, name, **kwargs):
    if rank == 0:
        print(json.dumps(dict(stage=name, **kwargs)), flush=True)


def checkpoint(group, rank, start, name):
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    stats = group.gather(torch.tensor(
        [elapsed, torch.cuda.memory_allocated() / 2**30, torch.cuda.max_memory_allocated() / 2**30],
        dtype=torch.float, device='cuda'))
    report(rank, name, seconds=stats[:, 0].max().item(), max_gib=stats[:, 1].max().item(),
           peak_gib=stats[:, 2].max().item())


def greedy(net, group, rank, ids, count, features):
    n = ids.shape[1]
    net.reset(1, n + count + 5)
    before = time.monotonic()
    logits, aux = net.forward(ids, n, features=features)
    checkpoint(group, rank, before, "prefill")
    assert torch.isfinite(logits).all()
    if features:
        assert aux.shape == (1, n, 6, 7168) and torch.isfinite(aux).all()
    values, indices = torch.topk(logits[0, -1].float(), 8)
    report(rank, 'next', token_ids=indices.tolist(), logits=values.tolist(),
           feature_rms=aux.float().square().mean((0, 1, 3)).sqrt().tolist() if features else [])
    result = []
    start = time.monotonic()
    for i in range(count):
        token = logits[:, -1].argmax(-1, keepdim=True)
        result.append(token)
        if i + 1 != count:
            logits, _ = net.forward(token, n + i + 1)
    output = torch.cat(result, 1)
    assert torch.equal(group.gather(output), output.expand(8, 1, count))
    report(rank, 'greedy', generated=output[0].tolist(), seconds=time.monotonic()-start)


def rollback(net, rank, ids):
    # Different per-row acceptance counts. After rejecting a suffix, the next
    # forward must see the accepted prefix only, including in the FP8 bank.
    b, span = 3, 16
    chunk = ids[:, :5].expand(b, 5).contiguous()
    follow = ids[:, 5:6].expand(b, 1).contiguous()
    net.reset(b, span)
    keeps = (1, 3, 5)
    net.forward(chunk, span, verify=True, last_only=False)
    net.commit(torch.tensor(keeps, dtype=torch.int32, device='cuda'))
    actual, _ = net.forward(follow, span)
    assert net.error.item() == 0 and net.lengths.tolist() == [i + 1 for i in keeps]
    # Replay in the same shapes with padding masked by cache lengths. Compare
    # to independently reset sequences of exactly each accepted length.
    for i, length in enumerate(keeps):
        net.reset(b, span)
        net.forward(chunk[:, :length].contiguous(), span)
        expected, _ = net.forward(follow, span)
        x = actual[i].float()
        y = expected[i].float()
        cos = torch.nn.functional.cosine_similarity(x, y).item()
        report(rank, 'rollback', keep=length, cosine=cos, max_abs=(x-y).abs().max().item(),
               top1_match=x.argmax().item() == y.argmax().item())
        if not cos > 0.98:
            raise AssertionError(f"Rollback cosine {cos} for {length}")


def timing(net, group, rank, b, t, iterations, graph):
    if (iterations + 5) * t > 2048:
        raise ValueError("Reduce timing repetitions")
    span = max(128, (iterations + 5) * t)
    net.reset(b, span)
    ids = torch.randint(0, 150000, (b, t), device="cuda")
    group.broadcast(ids)
    keep = torch.full((b,), t, dtype=torch.int32, device="cuda")

    def step():
        result = net.forward(ids, span, verify=True, features=False, last_only=False)
        net.commit(keep)
        return result

    for _ in range(2):
        out = step()
    torch.cuda.synchronize()
    if graph:
        capture = torch.cuda.CUDAGraph()
        dist.barrier()
        with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
            out = step()
        step_fn = capture.replay
        step_fn()
    else:
        step_fn = step
    torch.cuda.synchronize()
    times = [torch.cuda.Event(enable_timing=True) for _ in range(iterations + 1)]
    dist.barrier()
    times[0].record()
    for e in times[1:]:
        step_fn()
        e.record()
    torch.cuda.synchronize()
    durations = [s.elapsed_time(e) for s,e in zip(times,times[1:])]
    ok = bool(torch.isfinite(out[0]).all()) and not net.error.item()
    if not ok or net.lengths.tolist() != [(iterations+2+int(graph))*t] * b:
        raise AssertionError("Invalid state or output in timing loop")
    report(rank, "timing", b=b, t=t, span=span, graph=graph, repeats=iterations,
           median_ms=statistics.median(durations), samples_ms=durations,
           peak_gib=torch.cuda.max_memory_allocated()/2**30)


def speculate(net, group, rank, ids, args):
    """Real Kimi draft and target. One fixed prompt, distinct from official replay."""
    steps, n = args.verify_steps, ids.shape[1]
    capacity = n + 5 * steps
    if args.layers != 93 or capacity > 2048:
        raise ValueError("DFlash2 requires all layers and room for every candidate")
    net.reset(1, capacity)
    if not rank:
        draft_w = C.Weights(args.draft, args.draft_index, rank)
        draft = C.Draft(draft_w, net.embedding, net.head, 1)
        del draft_w
    logits, features = net.forward(ids, n, features=True)
    if not rank:
        rng = torch.Generator(device="cuda").manual_seed(args.seed)
        def uniforms(count):
            return torch.rand((1, count), device="cuda", generator=rng)
        anchor = C.sample_target(logits[:, 0], uniforms(1).flatten())
        draft.append(features, torch.full((1,), n, device='cuda', dtype=torch.int32))
        rows = []
    start = time.monotonic()
    for i in range(steps):
        if not rank:
            tokens, candidates, q = draft.propose(anchor, uniforms(4))
            block = torch.cat((anchor[:, None], tokens), 1)
        else:
            block = torch.empty((1, 5), device='cuda', dtype=torch.long)
        group.broadcast(block)
        logits, aux = net.forward(block, capacity, verify=True, features=True, last_only=False)
        if not rank:
            keep, anchor = C.verify_block(logits, tokens, candidates, q, uniforms(5))
            draft.append(aux, keep)
            rows.append(torch.cat((block.flatten(), keep.long(), anchor)))
        else:
            keep = torch.empty(1, device='cuda', dtype=torch.int32)
        group.broadcast(keep)
        net.commit(keep)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    assert not net.error.item()
    if not rank:
        trace = torch.stack(rows).tolist()
        counts = [row[5] for row in trace]
        generated = [v for row in trace for v in row[:row[5]]] + [trace[-1][-1]]
        assert net.lengths.item() == n + sum(counts)
        assert all(1 <= c <= 5 for c in counts)
        report(rank, 'dflash2', steps=steps, seed=args.seed, seconds=elapsed,
               avg_materialized=statistics.mean(counts), accepted_drafts=sum(counts)-steps,
               proposed=4*steps, keep_hist=[counts.count(x) for x in range(1,6)],
               generated=generated, blocks_keep_bonus=trace)
    dist.barrier()


def paged(net, group, rank, ids, args):
    """Compare the IPC/DCP8 path with expanded short attention, then cross 2k."""
    n = ids.size(1)
    net.reset(1, n+6)
    ref, _ = net.forward(ids, n)
    follow = ids[:, :1].contiguous()
    next_ref, _ = net.forward(follow, n+1)
    capacity = (max(n+6, args.paged)+63)//64
    weights = C.Weights(args.model, args.index, rank)
    net.enable_paged(weights, capacity+4, 3)
    del weights
    pages = torch.arange(capacity, 0, -1, dtype=torch.int32, device='cuda').view(1, -1)
    slots = torch.tensor([2], device='cuda', dtype=torch.int32)
    lengths = torch.zeros_like(slots)
    net.select(slots, pages, lengths)
    out, _ = net.forward(ids, n)
    net.copy_state(2, 1)
    net.clear(2)
    net.select(slots-1, pages, lengths)
    nxt, _ = net.forward(follow, n+1)
    def agreement(x, y):
        return torch.nn.functional.cosine_similarity(x.float().flatten(), y.float().flatten(), 0).item()
    cos = [agreement(ref, out), agreement(next_ref, nxt)]
    report(rank, 'dcp8', cosine=cos,
           ref_top1=[ref.argmax().item(), next_ref.argmax().item()],
           paged_top1=[out.argmax().item(), nxt.argmax().item()])
    assert all(c > 0.97 for c in cos) and net.lengths.item() == n+1
    total = n+1
    while total < args.paged:
        steps = min(args.paged-total, 512)
        data = torch.randint(0, 150000, (1, steps), device="cuda")
        group.broadcast(data)
        start = time.monotonic()
        total += steps
        logits, _ = net.forward(data, total)
        torch.cuda.synchronize()
        report(rank, 'paged_prefill', positions=total, chunk=steps, seconds=time.monotonic()-start)
        assert torch.isfinite(logits).all() and net.lengths.item() == total
    assert not net.error.item()
    dist.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--input", type=Path, required=True, help="JSON object with input_ids")
    p.add_argument("--layers", type=int, default=93)
    p.add_argument("--generate", type=int, default=16)
    p.add_argument("--timing", type=int, default=0)
    p.add_argument("--graph", action='store_true')
    p.add_argument("--no-rollback", action='store_true')
    p.add_argument("--draft")
    p.add_argument("--draft-index")
    p.add_argument("--verify-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--paged", type=int, default=0, help="Test DCP8 up to this many positions")
    p.add_argument("--chunked", action="store_true", help="Use 16-step MMA KDA prefill")
    args = p.parse_args()
    prompt = json.loads(args.input.read_text())["input_ids"]
    if len(prompt) < 6 or len(prompt)+args.generate+5 > 2048 or args.generate < 1:
        raise ValueError("Expected a short prompt")
    if any(type(v) is not int or not 0 <= v < 163840 for v in prompt):
        raise ValueError("Input outside vocabulary")
    group, rank = rendezvous()
    torch.set_num_threads(4)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        before = time.monotonic()
        weights = C.Weights(args.model, args.index, rank)
        net = C.Network(weights, group, args.layers)
        net.chunked(args.chunked)
        del weights
        checkpoint(group, rank, before, "load")
        ids = torch.tensor([prompt], device="cuda")
        greedy(net, group, rank, ids, args.generate, args.layers == 93)
        if not args.no_rollback:
            rollback(net, rank, ids)
        if args.verify_steps:
            speculate(net, group, rank, ids, args)
        if args.timing:
            for b,t in [(1,1), (1,5), (48,1), (48,5)]:
                timing(net, group, rank, b, t, args.timing, args.graph)
        if args.paged:
            paged(net, group, rank, ids, args)
        checkpoint(group, rank, before, "finished")
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
