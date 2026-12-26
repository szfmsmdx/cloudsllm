"""Render, but never execute, one local role of the eight-GPU benchmark."""

import argparse
import json
import os
from pathlib import Path
import shlex


CONFIG = Path(__file__).resolve().parents[1] / "benchmarks" / "agentx.json"
SIMULATION_KEYS = (
    "SGLANG_SIMULATE_ACC_LEN",
    "SGLANG_SIMULATE_ACC_METHOD",
    "SGLANG_SIMULATE_ACC_TOKEN_MODE",
)


def validate(config, environ):
    for scope in (environ, config["worker_env"], config["frontend_env"], config["client_env"]):
        for name in scope:
            if name.startswith("SGLANG_SIMULATE_ACC_"):
                raise ValueError(f"Unset {name} before planning a real-acceptance run")
    if config["model"]["id"] != config["worker"]["served-model-name"]:
        raise ValueError("The server and replay client must use the same model")


def load():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    validate(config, os.environ)
    return config


def flags(options):
    for key, value in options.items():
        yield "--" + key
        if value is not True:
            yield from value if isinstance(value, list) else [value]


def worker(config):
    return ["python3", "-m", "dynamo.sglang", *flags(config["worker"])]


def client(config, concurrency, output):
    if concurrency < 1:
        raise ValueError("Concurrency must be positive")
    settings = config["client"]
    model = config["model"]["id"]
    return [
        "agentx", "profile", "--url", "http://127.0.0.1:8000",
        "--model", model, "--tokenizer", model, "--concurrency", str(concurrency),
        "--benchmark-duration", str(settings["benchmark_duration"]),
        "--warmup-grace-period", str(settings["warmup_grace_period"]),
        "--extra-inputs", json.dumps(settings["extra_inputs"], separators=(",", ":")),
        "--tokenizer-trust-remote-code", "--server-metrics", "http://127.0.0.1:7500/metrics",
        "--output-artifact-dir", output, "--public-dataset", config["dataset"]["profile"],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)
    roles.add_parser("worker", help="Dynamo SGLang worker in the pinned image")
    roles.add_parser("frontend", help="Dynamo frontend in the pinned image")
    replay = roles.add_parser("client", help="AgentX client against either server")
    replay.add_argument("--engine", choices=("sglang", "cloudsllm"), default="sglang",
                        help="Only changes the required server metric prefix")
    replay.add_argument("--concurrency", type=int, help="Override only for phase two")
    replay.add_argument("--out", required=True, help="A new AgentX artifact directory")
    args = parser.parse_args()
    try:
        config = load()
        role_env = config[args.role + "_env"]
        prefix = ["env"]
        if args.role == "worker":
            # Also strip inherited simulation variables if the command is copied to a new host.
            for key in SIMULATION_KEYS:
                prefix.extend(["-u", key])
            command = worker(config)
        elif args.role == "frontend":
            command = ["python3", "-m", "dynamo.frontend", *flags(config["frontend"])]
        else:
            role_env["AIPERF_REQUIRED_SERVER_METRIC_PREFIX"] = args.engine + ":"
            concurrency = args.concurrency if args.concurrency is not None else config["client"]["concurrency"]
            command = client(config, concurrency, args.out)
        print(shlex.join([*prefix, *(f"{k}={v}" for k, v in role_env.items()), *command]))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
