"""Optional PyTorch checks, run with PYTHONPATH=. python3 tests/draft_check.py."""

import argparse
import math
import unittest
from unittest.mock import patch

import torch

from tools import draft


def check_proposal(proposal):
    tokens, ids, probs = proposal
    batch = len(tokens)
    if tokens.shape != (batch, 4) or ids.shape != (batch, 4, 32) or probs.shape != ids.shape:
        raise AssertionError("Unexpected proposal shape")
    if not (ids == tokens.unsqueeze(-1)).any(dim=-1).all():
        raise AssertionError("Selected token outside top-32")
    if not ((probs >= 0) & (probs <= 1)).all():
        raise AssertionError("Invalid proposal probabilities")
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones_like(probs[..., 0]))


def check_model(model):
    """Only synthetic target features. This test cannot establish an acceptance rate."""
    cache = model.cache(2)
    device = cache.storage.device
    features = torch.randn(2, 17, len(draft.TAPS), draft.HIDDEN, device=device).bfloat16()
    counts = torch.tensor([9, 17], device=device, dtype=torch.int32)
    model.append(cache, features, counts)
    initial = cache.storage.clone()
    anchors = torch.tensor([23, 36], device=device)
    uniforms = torch.rand(2, 4, device=device)
    first = model.propose(cache, anchors, uniforms)
    check_proposal(first)
    torch.testing.assert_close(cache.storage, initial)
    again = model.propose(cache, anchors, uniforms)
    for a, b in zip(first, again):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    model.append(cache, features[:, :5], torch.tensor([0, 3], device=device))
    torch.testing.assert_close(cache.storage[:, 0], initial[:, 0])
    torch.testing.assert_close(cache.lengths, torch.tensor([9, 20], device=device))
    new = model.propose(cache, anchors, uniforms)
    check_proposal(new)
    for a, b in zip(first, new):
        torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
    if torch.equal(new.candidate_ids[1], first.candidate_ids[1]):
        raise AssertionError("Additional target context had no observable effect")
    cache.reset([0])
    torch.testing.assert_close(cache.lengths, torch.tensor([0, 20], device=device))


class DraftTest(unittest.TestCase):
    def test_selector_uses_actual_predecessor_and_keeps_conditional_q(self):
        # Two possible successors at each slot. The preferred successor
        # reverses when the actual previous token changes sign.
        ids = torch.tensor([[[0, 1]] * 4] * 2)
        unary = torch.zeros(2, 4, 2)
        hidden = torch.ones(2, 4, 1)
        code = torch.tensor([[-1.], [1.]])
        u = torch.tensor([[.5, .99, .5, .5], [.5, .01, .5, .5]])
        path = draft.select(torch.tensor([0, 1]), ids, unary, hidden, code, code, u)
        self.assertEqual(path.tokens.tolist(), [[0, 1, 1, 1], [1, 0, 0, 0]])
        p = math.exp(2) / (1 + math.exp(2))
        torch.testing.assert_close(path.conditional_probs[0, :, 0],
                                   torch.tensor([p, p, 1 - p, 1 - p]))

    def test_mask_before_and_after_ring_wrap(self):
        lengths = [0, 2, 1023, 1024, 1025, 1000003]
        visible = draft._visible(torch.tensor(lengths), 1024)
        for row, length in enumerate(lengths):
            for step in range(5):
                query = length + step
                correct = {i % 1024 if i < length else 1024 + i - length
                           for i in range(max(0, query - 1023), query + 1)}
                self.assertEqual(set(visible[row, step].nonzero().flatten().tolist()), correct)

    def test_dynamic_filters_share_groups_and_reset_between_blocks(self):
        x = torch.ones(2, 5, 32)
        x[0, -1] = 100
        base = torch.zeros(2, 2, 32)
        weights = torch.zeros(8, 32)
        weights[2, 0], weights[3, 0] = 1, 2
        weights[4, 0], weights[5, 0] = 3, 4
        a, b = draft._filters(x, base, weights)
        y = draft._conv(x, a)
        torch.testing.assert_close(y[:, 0], torch.zeros(2, 32))
        torch.testing.assert_close(y[1, 1], torch.tensor([1.] * 16 + [2.] * 16))
        torch.testing.assert_close(draft._conv(x, b)[1, 0], torch.tensor([3.] * 16 + [4.] * 16))

    def test_yarn_interleaved_rotation(self):
        freq = draft._yarn_freq("cpu")
        self.assertAlmostEqual(float(freq[0]), 1.)
        self.assertAlmostEqual(float(freq[-1]), 50000 ** (-31 / 32) / 32, places=10)
        x = torch.randn(2, 3, 64)
        a = torch.tensor([0, 1000, 900000])[:, None] * freq
        y = draft._rotate(x, (a.cos(), a.sin()))
        torch.testing.assert_close(x[:, 0], y[:, 0])
        torch.testing.assert_close(x.square().sum(dim=-1), y.square().sum(dim=-1))

    @patch.multiple(draft, HIDDEN=16, HEADS=2, VOCAB=64, MASK_ID=63, WINDOW=8)
    def test_five_layers_with_real_tap_count_and_ragged_ring(self):
        shapes = {"fc.weight": (16, 96), "hidden_norm.weight": (16,), "norm.weight": (16,),
                  "candidate_selector.hidden_projection.weight": (256, 16),
                  "candidate_selector.predecessor_codebook": (64, 256),
                  "candidate_selector.successor_codebook": (64, 256)}
        for i in range(5):
            shapes.update({f"layers.{i}.{name}": shape
                           for name, shape in draft.Draft.layer_shapes().items()})

        def read(key):
            shape = shapes[key]
            if len(shape) == 1:
                return torch.ones(shape, dtype=torch.bfloat16)
            if len(shape) == 3:
                base = torch.zeros(shape, dtype=torch.bfloat16)
                base[:, 0] = 1
                return base
            return (torch.randn(*shape) / math.sqrt(shape[-1])).bfloat16()

        model = draft.Draft(read, torch.randn(64, 16).bfloat16(), torch.randn(64, 16).bfloat16())
        check_model(model)
        # Ring contents after a single large append and sequential appends must agree.
        a, b = model.cache(2), model.cache(2)
        x = torch.randn(2, 17, 6, 16).bfloat16()
        model.append(a, x, torch.tensor([17, 3]))
        model.append(b, x[:, :5], torch.tensor([5, 3]))
        model.append(b, x[:, 5:], torch.tensor([12, 0]))
        torch.testing.assert_close(a.storage, b.storage)
        torch.testing.assert_close(a.lengths, b.lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft")
    parser.add_argument("--model")
    args = parser.parse_args()
    if bool(args.draft) != bool(args.model):
        parser.error("--draft and --model must be supplied together")
    torch.manual_seed(187)
    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DraftTest)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.model:
        model = draft.Draft.from_checkpoint(args.draft, args.model, "cuda")
        check_model(model)
        torch.cuda.synchronize()
        print(f"Real five-layer draft with synthetic target features passed. "
              f"Peak allocated {torch.cuda.max_memory_allocated() / (1 << 30):.2f} GiB.")
