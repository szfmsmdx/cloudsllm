"""Real-model acceptance, cache and timing checks for proposal-only CUDA graphs."""

import statistics

import torch


def equal(label, a, b):
    if not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)):
        raise AssertionError(f"Draft graph changed {label}")


def chain(p, executor, anchors, draws, save):
    # Start again from exactly the same page owners and cache slots. The
    # target commit mutates its lengths tensor, so keep a copy for validation.
    p.restore()
    b = p.b
    pages = p.pages(b, 2).roll(1, 0)
    slots = p.slots.roll(1)
    lengths = torch.full((b,), p.prefix + 62, dtype=torch.int32, device=slots.device)
    anchor = anchors.roll(1)
    blocks = []
    span = p.prefix + 62
    for coins in draws:
        before = lengths.clone()
        span += 5
        block = executor.run(slots, lengths, pages, anchor, span, coins)
        if p.net.error.item() or not ((block[:, 0] >= 1) & (block[:, 0] <= 5)).all():
            raise AssertionError("Invalid block commit")
        equal("cross-rank block", p.group.gather(block), block.expand(8, b, 6))
        equal("committed lengths", p.net.lengths, before + block[:, 0])
        blocks.append(block.clone())
        # Move requests, pages and anchors together to different DP owners.
        slots, pages = slots.roll(3), pages.roll(3, 0)
        lengths = p.net.lengths.roll(3)
        anchor = block[:, 5].long().roll(3)

    backup = p.master + 1
    if save:
        for i in range(b):
            p.net.copy_state(i, backup + i)
            p.draft.copy_state(i, backup + i)
    else:
        # Two pre-existing pinned slots suffice. This diagnostic runs
        # outside every timing interval and covers every physical row.
        for i in range(b):
            p.checkpoints.copy(i, 0, False)
            p.checkpoints.copy(backup + i, 1, False)
            if not p.checkpoints.equal(0, 1):
                raise AssertionError(f"Persistent target/draft state mismatch at slot {i}")
    p.net.select(slots, pages, lengths)
    logits = p.net.forward(anchor.view(b, 1), span + 1)[0]
    if not torch.isfinite(logits).all():
        raise AssertionError("Non-finite next-step logits")
    return torch.stack(blocks), logits


def run(p, anchors, coins, gold, scores, once):
    from network_probe import report

    width = (p.b + 7) // 8
    samples = p.a.samples
    if not p.graph.draft_graph_replays(width):
        startup = [once(p.graph, p.random((p.b, 9))) for _ in range(8)]
        if p.graph.draft_graph_replays(width) != 1:
            raise AssertionError("Expected first proposal graph replay on call eight")
        report(p.rank, "draft_graph_startup", local_rows=width, batch=p.b,
               warmup_ms=startup[:-1], capture_call_ms=startup[-1])
        p.memory()
    before = p.graph.draft_graph_replays(width)
    # Same state and sampling uniforms as the eager profile, after any
    # requested checkpoint restore. No target, append or collective capture.
    current, logits = once(p.graph, coins, True, True)
    equal("first block", current, gold)
    equal("first follow-up logits", logits, scores)
    draws = [p.random((p.b, 9)) for _ in range(2)]
    left = chain(p, p.eager, anchors, draws, True)
    right = chain(p, p.graph, anchors, draws, False)
    equal("reordered blocks", left[0], right[0])
    equal("reordered next logits", left[1], right[1])
    timings = [[], []]
    for i in range(samples):
        new_coins = p.random((p.b, 9))
        blocks = [None, None]
        for k in ((0, 1) if i % 2 == 0 else (1, 0)):
            elapsed, blocks[k] = once((p.eager, p.graph)[k], new_coins, paired=True)
            timings[k].append(elapsed)
        equal("timed block", *blocks)
    replays = p.graph.draft_graph_replays(width) - before
    if replays != samples + 3:
        raise AssertionError("Unexpected eager fallback during graph test")
    maxima = p.group.gather(torch.tensor(timings, device="cuda")).amax(0).tolist()
    report(p.rank, "draft_graph_exact", prefix=p.prefix, batch=p.b, local_rows=width,
           state_rows=p.b, two_block_exact=True, next_logits_exact=True, replays=replays,
           eager_max_rank_ms=maxima[0], graph_max_rank_ms=maxima[1],
           eager_p50_ms=statistics.median(maxima[0]), graph_p50_ms=statistics.median(maxima[1]))
