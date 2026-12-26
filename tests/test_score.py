"""Synthetic AgentX exports. No network, model weights or GPU required."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "score.py"


def request(index, prompt, cached, output, ttft, latency):
    return {
        "metadata": {"benchmark_phase": "profiling", "x_request_id": str(index)},
        "metrics": {
            "usage_prompt_tokens": {"value": prompt, "unit": "tokens"},
            "usage_prompt_cache_read_tokens": {"value": cached, "unit": "tokens"},
            "usage_completion_tokens": {"value": output, "unit": "tokens"},
            "time_to_first_token": {"value": ttft, "unit": "ms"},
            "request_latency": {"value": latency, "unit": "ms"},
        },
    }


class ScoreTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = [
            {"metadata": {"benchmark_phase": "warmup"}},
            request(1, 2000, 0, 1, 10, 10),
            request(2, 4000, 3000, 3, 20, 40),
            request(3, 20000, 0, 5, 60, 180),
            {"metadata": {"benchmark_phase": "profiling"}, "error": {"message": "private"}},
        ]
        self.summary = {
            "request_count": {"avg": 3, "unit": "requests"},
            "completed_request_count": {"avg": 4, "unit": "requests"},
            "benchmark_duration": {"avg": 2.5, "unit": "sec"},
            "total_usage_prompt_tokens": {"avg": 26000, "unit": "tokens"},
            "total_usage_prompt_cache_read_tokens": {"avg": 3000, "unit": "tokens"},
            "total_usage_completion_tokens": {"avg": 9, "unit": "tokens"},
        }

    def invoke(self, *args):
        (self.root / "profile_export.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8"
        )
        (self.root / "profile_export_aiperf.json").write_text(
            json.dumps(self.summary), encoding="utf-8"
        )
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(self.root), *args], capture_output=True, text=True
        )

    def report(self, *args):
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("private", result.stdout)
        return json.loads(result.stdout)

    def test_usage_and_time_are_weighted_by_exported_tokens_and_duration(self):
        score = self.report()
        self.assertEqual(score["duration_s"], 2.5)
        self.assertEqual(score["output_tokens_per_second_per_gpu"], 9 / 2.5 / 8)
        self.assertAlmostEqual(score["cache_hit_rate"], 3000 / 26000)
        self.assertEqual(score["ttft_ms"], dict(n=3, mean=30, p50=20, p90=52))
        self.assertEqual(score["tpot_ms"], dict(n=2, mean=20, p50=20, p90=28))

    def test_cold_ttft_excludes_hits_and_uses_half_open_bins(self):
        bins = self.report()["zero_cached_ttft_ms"]
        self.assertEqual(bins["[2000,20000)"]["n"], 1)
        self.assertEqual(bins["[20000,50000)"]["mean"], 60)
        self.assertEqual(bins["[130000,inf)"], dict(n=0, mean=None, p50=None, p90=None))

    def test_cancellations_require_phase_evidence(self):
        self.rows.append({"metadata": {"benchmark_phase": "profiling", "was_cancelled": True}})
        status = self.report()["requests"]
        self.assertEqual(status["success"], 3)
        self.assertEqual(status["failed"], 1)
        self.assertEqual(status["cancelled_in_export"], 1)
        self.assertEqual(status["completed_success_rate"], 0.75)
        self.assertIsNone(status["cancelled"])
        self.assertIsNone(status["success_rate_including_cancellations"])
        phase = self.root / "phase.log"
        sent = "Phase profiling (profiling) sending complete | sent=6, completed=3, in_flight=3\n"
        done = "Phase profiling (profiling) complete | completed=4, cancelled=2, errors=1"
        phase.write_text(sent + done)
        status = self.report("--phase-log", phase)["requests"]
        self.assertEqual(status["sent"], 6)
        self.assertEqual(status["cancelled"], 2)
        self.assertEqual(status["success_rate_including_cancellations"], 0.5)
        for value in ("0", "80", "1,000"):
            phase.write_text(sent + done.replace("errors=1", "errors=" + value))
            self.assert_rejected("--phase-log", phase)
        phase.write_text(sent + done.replace("completed=4", "completed=3"))
        self.assert_rejected("--phase-log", phase)
        phase.write_text(sent.replace("sent=6", "sent=7") + done)
        self.assert_rejected("--phase-log", phase)
        phase.write_text(done)
        self.assert_rejected("--phase-log", phase)

    def test_postprocessing_errors_do_not_increment_credit_errors(self):
        phase = self.root / "phase.log"
        self.rows[-1]["error"] = {"type": "InvalidInferenceResultError", "message": "private"}
        phase.write_text("Phase profiling (profiling) sending complete | sent=4, completed=4\n"
                         "Phase profiling (profiling) complete | completed=4, cancelled=0, errors=0")
        status = self.report("--phase-log", phase)["requests"]
        self.assertEqual(status["invalid_inference_results"], 1)
        self.assertEqual(status["credit_errors"], 0)
        self.assertEqual(status["failed"], 1)
        self.assertEqual(status["success_rate_including_cancellations"], .75)
        self.rows[-1]["error"]["type"] = "TimeoutError"
        self.assert_rejected("--phase-log", phase)

    def assert_rejected(self, *args):
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("error:", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_reject_invalid_usage_and_timing(self):
        for field, value in [
            ("usage_completion_tokens", -1),
            ("usage_prompt_cache_read_tokens", 2001),
            ("time_to_first_token", float("nan")),
            ("request_latency", 9),
        ]:
            with self.subTest(field=field):
                self.rows[1] = request(1, 2000, 0, 1, 10, 10)
                self.rows[1]["metrics"][field]["value"] = value
                self.assert_rejected()
        self.rows[1] = request(1, 2000, 0, 1, 10, 10)
        del self.rows[1]["metrics"]["usage_prompt_cache_read_tokens"]
        self.assert_rejected()

    def test_reject_duplicate_ids_bad_units_and_inconsistent_exports(self):
        self.rows[1]["metadata"]["x_request_id"] = "2"
        self.assert_rejected()
        self.rows[1]["metadata"]["x_request_id"] = "1"
        self.summary["benchmark_duration"]["unit"] = "ms"
        self.assert_rejected()
        self.summary["benchmark_duration"]["unit"] = "sec"
        self.rows.pop()
        self.assert_rejected()

    def test_reject_zero_output_even_if_summary_matches(self):
        self.rows[1] = request(1, 2000, 0, 0, 10, 10)
        self.summary["total_usage_completion_tokens"]["avg"] = 8
        self.assert_rejected()

    def test_reject_context_skips_in_profiling(self):
        self.rows.append({"metadata": {"benchmark_phase": "profiling", "context_overflow_skip": True}})
        self.assert_rejected()


if __name__ == "__main__":
    unittest.main()
