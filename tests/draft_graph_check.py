"""Eight-rank proposal-only CUDA graph QA. No acceptance or service metrics."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from distributed_draft_check import layout_check, target_matrices


def equal(label, left, right):
    if not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)):
        raise AssertionError(f"{label} differs from eager execution")


def schedule(rows):
    # After seven calls for each enabled shape, capture on the smallest
    # (padded) batch and reuse for each larger batch. Interleave both sizes.
    sizes = sorted(rows)
    sequence = [1, 7, 32] + [n * 8 for n in (5, 6) if n not in rows]
    sequence += [n * 8 for _ in range(7) for n in sizes]
    sequence += [n * 8 - 7 + i for i in range(8) for n in sizes]
    return sequence + [17] + [n * 8 for n in reversed(sizes)]


def random(group, *shape, kind="fp"):
    if kind == "features":
        result = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    elif kind == "ids":
        result = torch.randint(163840, shape, device="cuda")
    elif kind == "slots":
        result = torch.randperm(48, device="cuda", dtype=torch.int32)[:shape[0]]
    else:
        result = torch.rand(*shape, device="cuda")
    group.broadcast(result)
    return result


def seed_ring(group, draft):
    # Prefixes surrounding the window boundary, including unused ring bytes.
    slots = torch.arange(6, device="cuda", dtype=torch.int32)
    draft.select(slots)
    draft.append(random(group, 6, 1031, 6, 7168, kind="features"),
                 torch.tensor([0, 1, 5, 1022, 1024, 1031], device="cuda", dtype=torch.int32))
    for i in range(6, 48):
        draft.copy_state(i % 6, i)
    for i in range(48):
        draft.copy_state(i, i + 48)


def memory():
    torch.cuda.synchronize()
    return (torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), torch.cuda.mem_get_info()[0])


def check(group, draft, eager, graph, rows, rank):
    seed_ring(group, draft)
    visits, held = {5: 0, 6: 0}, {}
    cases = schedule(rows)
    for i, batch in enumerate(cases):
        n = (batch + 7) // 8
        if n in rows:
            visits[n] += 1
        slots = random(group, batch, kind="slots")
        original = slots + 48
        anchor = random(group, batch, kind="ids")
        coins = random(group, batch, 9)
        u4, u5 = coins[:, :4].contiguous(), coins[:, 4:].contiguous()
        if i == len(cases) - len(rows) - 1:
            # Preserve ring bytes across reset, then change slot ownership.
            draft.reset()
        if visits.get(n, 0) > 8:
            draft.clear(0)
            draft.clear(48)
            draft.copy_state(2, 1)
            draft.copy_state(50, 49)
        gold, expected = eager.propose(original, anchor, u4)
        before = torch.cuda.get_rng_state()
        capture = n in rows and visits[n] == 8
        if capture:
            baseline = memory()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        tokens, path = graph.propose(slots, anchor, u4)
        if capture:
            after = memory()
            delta = torch.tensor([(time.perf_counter() - start) * 1000,
                                  (after[0] - baseline[0]) / 2**20,
                                  (after[1] - baseline[1]) / 2**20,
                                  (baseline[2] - after[2]) / 2**20,
                                  (torch.cuda.max_memory_allocated() - baseline[0]) / 2**20],
                                 device="cuda")
            worst = group.gather(delta).amax(dim=0).tolist()
            if not rank:
                print(json.dumps(dict(capture_rows=n, max_rank_capture_call_ms=worst[0],
                                      max_allocated_delta_mib=worst[1], max_reserved_delta_mib=worst[2],
                                      max_device_used_delta_mib=worst[3],
                                      max_peak_allocated_delta_mib=worst[4])), flush=True)
        equal("generator state", before, torch.cuda.get_rng_state())
        equal("uniforms", u4, coins[:, :4])
        equal("gathered IDs", gold, tokens)
        for label, left, right in zip(("local tokens", "candidate IDs", "conditional q"), expected, path):
            equal(label, left, right)
        if not torch.isfinite(path[2]).all():
            raise AssertionError("Non-finite draft probabilities")
        for previous, saved in held.values():
            for live, clone in zip(previous, saved):
                equal("previous proposal", live, clone)
        if n in rows:
            held[n] = (path, tuple(x.clone() for x in path))
        if not draft.same_state(0, 48, 48):
            raise AssertionError("Proposal changed the ring or length")
        logits = random(group, batch, 5, 163840, kind="features")
        ref_keep, ref_bonus = eager.verify(logits, expected, u5)
        keep, bonus = graph.verify(logits, path, u5)
        equal("verified prefix", ref_keep, keep)
        equal("correction", ref_bonus, bonus)
        features = random(group, batch, 5, 6, 7168, kind="features")
        eager.append(original, features, ref_keep)
        graph.append(slots, features, keep)
        if not draft.same_state(0, 48, 48):
            raise AssertionError("Append diverged in FP8 ring bytes or lengths")
        for width in visits:
            if graph.graph_replays(width) != max(0, visits[width] - 7):
                raise AssertionError("Unexpected capture, skipped replay or eager-only execution")
    if not rank:
        print(json.dumps(dict(draft_graph_exact=True, batches=cases,
                              replays={n: graph.graph_replays(n) for n in rows})), flush=True)


def bench(group, eager, graph, batch, rank):
    # Read-only proposals on matched inputs. Include the local input copies,
    # output clones and the existing DP8 token gather. No target is executed.
    samples = [[], []]
    for i in range(12):
        slots = random(group, batch, kind="slots")
        anchor = random(group, batch, kind="ids")
        u4 = random(group, batch, 4)
        outputs = [None, None]
        for k in ((0, 1) if i % 2 == 0 else (1, 0)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs[k] = (eager, graph)[k].propose(slots, anchor, u4)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if i >= 2:
                samples[k].append(elapsed)
        for a, b in zip(outputs[0][1], outputs[1][1]):
            equal("timed path", a, b)
        equal("timed tokens", outputs[0][0], outputs[1][0])
    slowest = group.gather(torch.tensor(samples, device="cuda")).amax(dim=0).tolist()
    if not rank:
        print(json.dumps(dict(batch=batch, stage="propose_with_gather",
                              eager_max_rank_ms=slowest[0], graph_max_rank_ms=slowest[1],
                              eager_p50_ms=statistics.median(slowest[0]),
                              graph_p50_ms=statistics.median(slowest[1]))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft", type=Path)
    p.add_argument("--draft-index", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--rows", choices=("5", "6", "5,6"), default="5,6")
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()
    rows = tuple(map(int, args.rows.split(",")))
    layout_check()
    if not any((args.draft, args.draft_index, args.model, args.bench)):
        for n in rows:
            batches = [b for b in schedule(rows) if (b + 7) // 8 == n][7:]
            assert set(batches) == set(range(n * 8 - 7, n * 8 + 1))
        print(f"Capture schedule covers every enabled full batch after warm-up, rows={rows}")
        return
    if not all((args.draft, args.draft_index, args.model)):
        p.error("Supply all paths to test the real draft")
    from tools.network_probe import C, rendezvous
    group, rank = rendezvous()
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(7363)
        embedding, head = target_matrices(args.model)
        weights = C.Weights(str(args.draft), str(args.draft_index), rank)
        draft = C.Draft(weights, embedding, head, 96)
        eager = C.DistributedDraft(draft, group)
        graph = C.DistributedDraft(draft, group, args.rows)
        check(group, draft, eager, graph, rows, rank)
        if args.bench:
            for n in rows:
                for b in (n * 8 - 7, n * 8):
                    bench(group, eager, graph, b, rank)
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
