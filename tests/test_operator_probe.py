import unittest

from tools.operator_probe import MARKERS, stage_ms, summarize


def events(step=1):
    points = [("begin", 0, 0)]
    for i in range(93):
        for label in MARKERS:
            detail = int(i % 4 == 3 or i == 92) if label == "attn_core" else i
            points.append((label, detail, len(points) * step))
    points.append(("end", 0, len(points) * step))
    return points


def rows(rank):
    return [dict(name="test", contexts=[128], rep=k, rank=rank, mode="graph", seed=k,
                 anchor=[1], coins=[[0.5] * 9], keep=[1], output=[[1, 9, 0, 0, 0, 0]],
                 events=events(2 if rank == k else 1)) for k in range(8)]


class ProbeTest(unittest.TestCase):
    def test_boundaries(self):
        ms = stage_ms(events())
        self.assertEqual(ms["target"], 652)
        self.assertEqual(ms["kda"], 69 * 3)
        self.assertEqual(ms["dsa"], 24 * 3)
        self.assertEqual(ms["between"], 92)
        self.assertEqual(ms["ffn"], 93 * 3)
        self.assertEqual(ms["moe"], 92)

    def test_invalid_probe(self):
        for bad in [("attn_core", 1, 2), ("attn_core", 0, 0),
                    ("wrong", 0, 2), ("attn_core", 0, float("nan"))]:
            trace = events()
            trace[2] = bad
            with self.assertRaises(ValueError):
                stage_ms(trace)

    def test_max_before_median(self):
        ranks = [rows(r) for r in range(8)]
        self.assertEqual(summarize(ranks)["test"]["target"], 1304)
        ranks[-1].pop()
        with self.assertRaises(ValueError):
            summarize(ranks)
        with self.assertRaises(ValueError):
            summarize([stream[:7] for stream in ranks])
        ranks[-1][0]["keep"] = [2]
        with self.assertRaisesRegex(ValueError, "disagrees"):
            summarize(ranks)
