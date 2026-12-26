"""Exercise DP8 draft partitioning, replicated state and CUDA Graph replay.

Run the layout check locally with PYTHONPATH=. python3 tests/distributed_draft_check.py.
On eight B300s, after building the native extension and draft index:

  PYTHONPATH=build/gpu:. torchrun --standalone --nproc-per-node=8 \
      tests/distributed_draft_check.py --draft "$DRAFT" --draft-index build/draft.tsv \
      --model "$MODEL" --graph --bench

The target features and logits are synthetic. Timings exclude target inference
and do not establish acceptance rates or serving performance.
"""
import argparse
from pathlib import Path
import statistics

import torch


def partition(batch, rank):
    count = (batch + 7) // 8
    return [(rank * count + i) % batch for i in range(count)]


def layout_check():
    for batch in range(1, 49):
        rows = [partition(batch, r) for r in range(8)]
        assert all(len(row) == len(set(row)) for row in rows)
        assert [i for row in rows for i in row][:batch] == list(range(batch))
    print("DP8 layout covers batch sizes 1 through 48")


def target_matrices(model):
    from tools.weight_map import read_header

    path = model / "model-00094-of-000096.safetensors"
    data = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
    index = {key: (dtype, shape, offset, length)
             for key, dtype, shape, offset, length in read_header(path)}

    def get(key):
        dtype, shape, start, length = index["language_model." + key + ".weight"]
        if dtype != "BF16" or tuple(shape) != (163840, 7168):
            raise ValueError(f"Unexpected target matrix {key}")
        return data[start:start + length].view(torch.bfloat16).view(shape).cuda()

    return get("model.embed_tokens"), get("lm_head")


def check(native, group, rank, draft, dp, batch, graph, bench):
    device = torch.device("cuda", rank)
    torch.manual_seed(8873 + batch)
    rows = torch.tensor(partition(batch, rank), device=device)
    slots = torch.randperm(batch, device=device, dtype=torch.int32)
    original = slots + 48
    anchor = torch.randint(163840, (batch,), device=device)
    features = torch.randn(batch, 5, 6, 7168, dtype=torch.bfloat16, device=device)
    counts = (torch.arange(batch, device=device, dtype=torch.int32) % 5) + 1
    logits = torch.randn(batch, 5, 163840, dtype=torch.bfloat16, device=device)
    u4, u5 = torch.rand(batch, 4, device=device), torch.rand(batch, 5, device=device)
    for x in (slots, anchor, features, counts, logits, u4, u5):
        group.broadcast(x)
    original.copy_(slots + 48)
    draft.reset()
    draft.select(original)
    draft.append(features, counts)
    dp.append(slots, features, counts)

    def step():
        tokens, local = dp.propose(slots, anchor, u4)
        keep, bonus = dp.verify(logits, local, u5)
        return tokens, local, keep, bonus

    def check_result(output):
        tokens, local, keep, bonus = output
        # Run a single independent draft with identical GEMM dimensions.
        # A full-batch GEMM may round differently near a top-k tie.
        draft.select(original[rows])
        reference = draft.propose(anchor[rows], u4[rows])
        for a, b in zip(local, reference):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        expected = [group.gather(x.contiguous()).flatten(0, 1)[:batch] for x in reference]
        torch.testing.assert_close(tokens, expected[0], atol=0, rtol=0)
        # Full-batch correction with all owner probabilities probes both
        # allgathers, including batches smaller than or indivisible by eight.
        ref_keep, ref_bonus = native.verify_block(logits, *expected, u5)
        torch.testing.assert_close(keep, ref_keep, atol=0, rtol=0)
        torch.testing.assert_close(bonus, ref_bonus, atol=0, rtol=0)
        assert keep.is_contiguous() and bonus.is_contiguous() and tokens.is_contiguous()

    first = step()
    check_result(first)
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
            recorded = step()
        capture.replay()
        check_result(recorded)
    # Commit the actual accepted rows, reassign them to different ranks and
    # update the static graph inputs without recapturing the graph.
    draft.select(original)
    draft.append(features, first[2])
    dp.append(slots, features, first[2])
    anchor.copy_(first[3].roll(1))
    slots.copy_(slots.roll(1))
    original.copy_(original.roll(1))
    u4.copy_(u4.roll(1, 1))
    u5.copy_(u5.roll(1, 1))
    if graph:
        capture.replay()
        check_result(recorded)
    else:
        check_result(step())
    torch.cuda.synchronize()
    if rank == 0:
        print(f"B{batch} replicated slots, owner proposals, block correction and replay passed")

    if not bench:
        return

    def full():
        draft.select(original)
        proposal = draft.propose(anchor, u4)
        keep, _ = native.verify_block(logits, *proposal, u5)
        draft.append(features, keep)

    def distributed():
        _, _, keep, _ = step()
        dp.append(slots, features, keep)

    for name, run in (("single-replica", full), ("DP8", distributed)):
        for _ in range(3):
            run()
        if graph:
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured, stream=torch.cuda.current_stream()):
                run()
            run = captured.replay
            run()
        torch.cuda.synchronize()
        times = []
        for _ in range(9):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                run()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 5)
        # Each card runs the independent reference in parallel for the first
        # row. Report the slowest per-rank median in both measurements.
        slowest = group.gather(torch.tensor([statistics.median(times)], device=device)).max()
        if rank == 0:
            print(f"B{batch} {name} graph={graph} max_rank_median_ms={slowest.item():.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--draft-index", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 7, 9, 17, 47, 48])
    args = parser.parse_args()
    if args.draft is None and args.draft_index is None and args.model is None:
        layout_check()
        return
    if not (args.draft and args.draft_index and args.model and all(1 <= b <= 48 for b in args.batches)):
        parser.error("Supply all checkpoint paths and batches in 1..48")
    from tools.network_probe import C, rendezvous
    group, rank = rendezvous()
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        embedding, head = target_matrices(args.model)
        weights = C.Weights(str(args.draft), str(args.draft_index), rank)
        draft = C.Draft(weights, embedding, head, 96)
        dp = C.DistributedDraft(draft, group)
        for batch in args.batches:
            check(C, group, rank, draft, dp, batch, args.graph, args.bench and batch == max(args.batches))
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
