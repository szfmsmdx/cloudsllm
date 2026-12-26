import json
import unittest

from tools.stage_report import RATE_NAMES, estimate, rates, summarize


class TrafficTest(unittest.TestCase):
    def setUp(self):
        self.measured = dict(hbm=6.5, gemm=1700, h2d=47, d2h=33, exchange=540, reduce=650)
        self.row = dict(phase="verify", batch=48, steps=5, span=8192, visible=240*8189, total_ms=125,
                        stage_ms={"attention": 50, "experts": 75}, critical_experts=92*448,
                        critical_routes=92*240*8)

    def test_critical_weights_and_bytes(self):
        e = estimate(self.row, self.measured)
        self.assertAlmostEqual(e["expert_weight_gb"], 92*448*4386816/1e9)
        self.assertEqual(e["exchange_out_gb"], 24*30*(8192*4+96*128*2)*7/8/1e9)
        self.assertEqual(e["resource_floor_ms"], max(e[n] for n in ["fabric_ms", "bf16_ms", "hbm_ms"]))
        self.assertGreater(e["weight_gb"], e["expert_weight_gb"])
        self.assertLess(e["resource_floor_ms"], self.row["total_ms"])

    def test_partial_rows_reduce_score_traffic(self):
        full = estimate(self.row, self.measured)
        self.row["visible"] = 240*3000
        self.row["pushed_positions"] = 240*3008
        compact = estimate(self.row, self.measured)
        self.assertLess(compact["exchange_out_gb"], full["exchange_out_gb"])

    def test_restore_bytes(self):
        row = dict(phase="restore", batch=300, steps=0, span=400000, visible=0, total_ms=10)
        self.assertEqual(estimate(row, self.measured)["bytes"], 300*159744)
        self.assertAlmostEqual(estimate(row, self.measured)["host_ms"], 300*159744/47e6)

    def test_rates_and_event_checks(self):
        lines = [json.dumps(dict(name=name, unit=unit, rates=[self.measured[k]]*8))
                 for k, (name, unit) in RATE_NAMES.items()]
        self.assertEqual(rates(lines), self.measured)
        with self.assertRaises(ValueError):
            rates(lines[:-1])
        record = summarize(["gpu_pass " + json.dumps(self.row)], self.measured)
        self.assertEqual(next(iter(record["passes"][0]["stage_ms"])), "experts")
        self.row["total_ms"] = 12
        with self.assertRaises(ValueError):
            summarize(["gpu_pass " + json.dumps(self.row)], self.measured)
