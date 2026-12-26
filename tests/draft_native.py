"""Test the compiled sampler on CPU. Pass --draft, --index and --model for CUDA.

PYTHONPATH=.:build/gpu python3 tests/draft_native.py
"""
import argparse
import math
from pathlib import Path

import torch
import _cloudsllm as native

from tools.draft import Draft, HIDDEN


def nucleus(logits):
    weights = [math.exp(value - max(logits)) for value in logits]
    mass = sum(weights)
    running = 0
    for cutoff in sorted(weights, reverse=True):
        running += cutoff
        if running >= 0.95 * mass:
            break
    kept = [weight if weight >= cutoff else 0.0 for weight in weights]
    return [weight / sum(kept) for weight in kept]


def scalar_block(logits, path, candidate_ids, proposal, coins):
    """Independent scalar implementation of Sun et al., arXiv:2403.10444, Alg. 2."""
    target = [nucleus(row) for row in logits]
    q = []
    r = [1.]
    for token, ids, probs, p in zip(path, candidate_ids, proposal, target):
        row = [0.] * len(p)
        for idx, prob in zip(ids, probs):
            row[idx] = prob
        q.append(row)
        r.append(min(1., r[-1] * p[token] / row[token]))

    def correction(n):
        if n == 4:
            return target[n]
        return [max(0., r[n] * p - d) for p, d in zip(target[n], q[n])]

    for n in range(4, 0, -1):
        h = r[n]
        if n < 4 and 0 < h < 1:
            mass = sum(correction(n))
            h = mass / (mass + 1 - h)
        if coins[n - 1] < h:
            break
    else:
        n = 0
    row = correction(n)
    threshold = coins[-1] * sum(row)
    for token, prob in enumerate(row):
        threshold -= prob
        if threshold < 0:
            return n + 1, token
    raise AssertionError("Empty correction")


def sampler_test(device):
    # All tied entries at the boundary survive, including the final token.
    logits = torch.zeros(1, 40, device=device)
    got = native.sample_target(logits, torch.tensor([0.999], device=device))
    assert got.tolist() == [39]
    # A single token exceeding p must be the only candidate.
    logits[0, 7] = 24
    assert native.sample_target(logits, torch.tensor([0.99], device=device)).tolist() == [7]
    # Joint prefix acceptance can recover after a weak first proposal.
    p = torch.tensor([[[.25, .75], [.75, .25], [.90, .10], [.90, .10], [.25, .75]]],
                     device=device)
    q = torch.tensor([[[.50, .50], [.25, .75], [.80, .20], [.80, .20]]], device=device)
    values = torch.zeros(1, 4, dtype=torch.long, device=device)
    ids = torch.arange(2, device=device).expand(1, 4, 2)
    coins = torch.full((1, 5), 0.75, device=device)
    keep, bonus = native.verify_block(p.log(), values, ids, q, coins)
    assert keep.tolist() == [5] and bonus.tolist() == [1]
    assert keep.dtype == torch.int32 and bonus.dtype == torch.long

    batch, vocab, k = 384, 17, 6
    logits = torch.randn(batch, 5, vocab)
    ids = torch.randn(batch, 4, vocab).topk(k, dim=-1).indices
    q = torch.randn(batch, 4, k).softmax(-1)
    chosen = torch.multinomial(q.flatten(0, 1), 1).view(batch, 4, 1)
    tokens = ids.gather(2, chosen).squeeze(-1)
    coins = torch.rand(batch, 5)
    inputs = (logits, tokens, ids, q, coins)
    expected = [scalar_block(*row) for row in zip(*(v.tolist() for v in inputs))]
    keep, bonus = native.verify_block(*(v.to(device) for v in inputs))
    assert list(zip(keep.tolist(), bonus.tolist())) == expected
    assert set(keep.tolist()) == {1, 2, 3, 4, 5}
    print(f"{device} sampler: block recovery, top-p ties and {batch} scalar cases passed")


def marginal_test():
    # Known independent target and draft models. The first output of each
    # block is either an accepted proposal or a correction; its distribution
    # must recover the truncated target even under strong draft disagreement.
    count = 65536
    rng = torch.Generator().manual_seed(707)
    p = torch.tensor([.70, .22, .06, .02])
    q = torch.tensor([.15, .65, .18, .02])
    ids = torch.arange(4).expand(count, 4, 4)
    path = torch.multinomial(q, count * 4, replacement=True, generator=rng).view(count, 4)
    keep, bonus = native.verify_block(p.log().expand(count, 5, 4), path, ids,
                                      q.expand_as(ids), torch.rand(count, 5, generator=rng))
    first = torch.where(keep > 1, path[:, 0], bonus)
    probs = torch.bincount(first, minlength=4).float() / count
    expected = p.clone()
    expected[-1] = 0
    expected /= expected.sum()
    torch.testing.assert_close(probs, expected, rtol=0, atol=0.009)
    assert probs[-1].item() == 0
    print(f"{count} independent sampled blocks: maximum first-token frequency error "
          f"{(probs-expected).abs().max().item():.6f}")


def native_draft_test(args):
    # Execute both implementations against identical real parameters and
    # synthetic AttnRes features. Retain only one copy of the 2 target matrices.
    model = Draft.from_checkpoint(args.draft, args.model, "cuda")
    cache = model.cache(2)
    x = torch.randn(2, 17, 6, HIDDEN, device="cuda", dtype=torch.bfloat16)
    counts = torch.tensor([9, 17], device="cuda", dtype=torch.int32)
    keep = torch.tensor([1, 5], device="cuda", dtype=torch.int32)
    anchor = torch.tensor([23, 36], device="cuda")
    coins = torch.rand(2, 4, device="cuda")
    model.append(cache, x, counts)
    first = model.propose(cache, anchor, coins)
    model.append(cache, x[:, :5], keep)
    second = model.propose(cache, anchor, coins)
    embedding, head = model.embedding, model.lm_head
    del model, cache
    weights = native.Weights(str(args.draft), str(args.index), 0)
    decoder = native.Draft(weights, embedding, head, 4)
    decoder.select(torch.tensor([3, 1], dtype=torch.int32, device="cuda"))

    def check(reference):
        actual = decoder.propose(anchor, coins)
        for a, b in zip(actual, reference):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual[2].sum(-1), torch.ones(2, 4, device="cuda"))

    decoder.append(x, counts)
    check(first)
    decoder.copy_state(3, 0)
    decoder.copy_state(1, 2)
    decoder.clear(3)
    decoder.clear(1)
    decoder.select(torch.tensor([0, 2], device="cuda"))
    check(first)
    decoder.append(x[:, :5], keep)
    check(second)
    decoder.reset()
    decoder.append(x, counts)
    check(first)
    torch.cuda.synchronize()
    print("Real five-layer native draft matched eager reference for prefill, slot copy, append and reset. "
          f"Peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if any(vars(args).values()) and not all(vars(args).values()):
        parser.error("Supply all three checkpoint arguments for the GPU checks")
    torch.manual_seed(492)
    torch.set_num_threads(2)
    sampler_test("cpu")
    marginal_test()
    if args.draft:
        sampler_test("cuda")
        native_draft_test(args)
