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

    def test_checkpoint_traffic(self):
        row = dict(phase="checkpoint_load", batch=1, steps=0, span=0, visible=0, total_ms=3)
        self.assertAlmostEqual(estimate(row, self.measured)["host_ms"], 59120648/47e6)
        self.assertAlmostEqual(estimate(dict(row, phase="checkpoint_save"), self.measured)["host_ms"],
                               59120648/33e6)

    def test_sharded_router_and_projection(self):
        old = estimate(self.row, self.measured)
        sharded = estimate(dict(self.row, gate_gather_rows=60, ffn_rs_layers=92), self.measured)
        gate = 60*32*4*7*92/1e9
        self.assertEqual(sharded["weight_gb"], old["weight_gb"])
        self.assertEqual(sharded["gate_gather_bus_gb"], gate)
        self.assertAlmostEqual(old["reduce_bus_gb"]-sharded["reduce_bus_gb"], 92*240*25088/1e9-gate)
        self.assertAlmostEqual(old["tflop"]-sharded["tflop"], 2*92*210*7168*3584/1e12)
        for bad in (dict(gate_gather_rows=25), dict(ffn_rs_layers=93), dict(ffn_rs_layers=-1)):
            with self.assertRaises(ValueError):
                estimate(dict(self.row, **bad), self.measured)

    def test_column_sharded_router(self):
        for cols in (112,224,448):
            report = estimate(dict(self.row, gate_gather_cols=cols), self.measured)
            self.assertEqual(report["gate_gather_bus_gb"], 240*cols*4*7*92/1e9)
        for bad in (dict(gate_gather_cols=64), dict(gate_gather_cols=112, gate_gather_rows=60)):
            with self.assertRaises(ValueError):
                estimate(dict(self.row, **bad), self.measured)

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
