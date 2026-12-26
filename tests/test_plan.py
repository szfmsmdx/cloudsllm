import copy
import json
import os
import shlex
import subprocess
import sys
import unittest

from tools import plan


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.config = plan.load()

    def test_client_matches_full_trace_recipe(self):
        args = plan.client(self.config, 56, "runs/test 1")
        self.assertEqual(args[:2], ["agentx", "profile"])
        for flag, value in {
            "--concurrency": "56",
            "--public-dataset": "semianalysis_cc_traces_weka_062126",
            "--benchmark-duration": "3600",
            "--warmup-grace-period": "3600",
            "--output-artifact-dir": "runs/test 1",
        }.items():
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn("--max-context-length", args)
        self.assertEqual(json.loads(args[args.index("--extra-inputs") + 1]), {
            "chat_template_kwargs": {"thinking": True}, "temperature": 1, "top_p": 0.95,
        })
        sweep = plan.client(self.config, 64, "runs/test 1")
        args[args.index("--concurrency") + 1] = "64"
        self.assertEqual(sweep, args)

    def test_real_worker(self):
        args = plan.worker(self.config)
        for key, value in {
            "--tensor-parallel-size": "8", "--expert-parallel-size": "2",
            "--dcp-size": "8", "--max-running-requests": "48",
            "--speculative-num-draft-tokens": "5", "--cuda-graph-max-bs-decode": "48",
        }.items():
            self.assertEqual(args[args.index(key) + 1], value)
        self.assertIn("--speculative-use-block-verification", args)
        proc = subprocess.run(
            [sys.executable, str(plan.__file__), "worker"], text=True, capture_output=True,
            env={**os.environ, "SGLANG_SIMULATE_ACC_LEN": "3.25"},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("SGLANG_SIMULATE_ACC_LEN", proc.stderr)
        self.assertNotIn("3.25", proc.stderr)

    def test_guard_against_drift(self):
        config = copy.deepcopy(self.config)
        config["worker_env"]["SGLANG_SIMULATE_ACC_METHOD"] = "override"
        with self.assertRaises(ValueError):
            plan.validate(config, {})
        with self.assertRaises(ValueError):
            plan.client(self.config, 0, "runs/no")

    def test_shell_quoting(self):
        path = "runs/a b;exit 1"
        output = subprocess.check_output(
            [sys.executable, str(plan.__file__), "client", "--out", path], text=True
        )
        args = shlex.split(output)
        self.assertEqual(args[args.index("--output-artifact-dir") + 1], path)
        self.assertIn("AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true", args)


if __name__ == "__main__":
    unittest.main()
