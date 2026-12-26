"""Summarize a single eight-GPU AgentX profile without exporting request data.

Rates are fractions. AIPerf can omit cancelled requests from its record export.
Provide the matching phase log for an inclusive success rate. The two metric
exports alone cannot establish model correctness or real speculative acceptance.
"""

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import re
from statistics import fmean


GPUS = 8
PROMPT_BOUNDS = (2000, 20000, 50000, 80000, 130000)
PHASE_SENT = re.compile(r"Phase profiling \(profiling\) sending complete \| sent=([\d,]+), ")
PHASE_END = re.compile(
    r"Phase profiling \(profiling\) complete \| completed=([\d,]+), cancelled=([\d,]+), errors=([\d,]+)"
)


def stats(values):
    """Linearly interpolate at (n - 1) * quantile."""
    if not values:
        return dict(n=0, mean=None, p50=None, p90=None)
    ordered = sorted(values)

    def percentile(q):
        position = (len(ordered) - 1) * q
        lo = math.floor(position)
        hi = math.ceil(position)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    return dict(n=len(values), mean=fmean(values), p50=percentile(0.5), p90=percentile(0.9))


def metric(metrics, name, unit, field="value"):
    item = metrics[name]
    value = item[field]
    if item["unit"] != unit or type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Expected a finite {name} in {unit}")
    if value < 0 or (unit in ("tokens", "requests") and value != int(value)):
        raise ValueError(f"Invalid {name}")
    return value


def phase_counts(path, completed, exported, credit_errors):
    if path is None:
        return None, None
    sent_counts, end_counts = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if match := PHASE_SENT.search(line):
                sent_counts.append(int(match[1].replace(",", "")))
            if match := PHASE_END.search(line):
                end_counts.append(tuple(int(v.replace(",", "")) for v in match.groups()))
    if len(sent_counts) != 1 or len(end_counts) != 1:
        raise ValueError("Expected one profiling send and one completion summary in the phase log")
    sent = sent_counts[0]
    logged, cancelled, errors = end_counts[0]
    # AgentX 1.0.14 CreditCounter.increment_returned counts errors within
    # completed credits. The inference result parser can invalidate a record
    # afterwards, without retroactively changing the worker's credit return.
    if (logged != completed or errors != credit_errors or cancelled < exported
            or sent != completed + cancelled):
        raise ValueError("Phase log does not match exported request counts")
    return sent, cancelled


def score(directory, phase_log=None):
    with (directory / "profile_export_aiperf.json").open(encoding="utf-8") as stream:
        summary = json.load(stream)
    duration = metric(summary, "benchmark_duration", "sec", "avg")
    if duration <= 0 or summary.get("was_cancelled"):
        raise ValueError("Expected a completed run with positive benchmark duration")

    ids = set()
    ttft, tpot = [], []
    cold = [[] for _ in PROMPT_BOUNDS]
    prompt = cached = output = failed = invalid_results = exported_cancelled = 0
    with (directory / "profile_export.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row["metadata"]
            if meta["benchmark_phase"] != "profiling":
                continue
            if meta.get("context_overflow_skip"):
                raise ValueError("Full-trace replay cannot skip requests for context overflow")
            if meta.get("was_cancelled"):
                exported_cancelled += 1
                continue
            if row.get("error") is not None:
                failed += 1
                # In AgentX 1.0.14 this class is created by
                # InferenceResultParser, after transport completion.
                if isinstance(row["error"], dict) and row["error"].get("type") == "InvalidInferenceResultError":
                    invalid_results += 1
                continue

            request_id = meta["x_request_id"]
            if not request_id or request_id in ids:
                raise ValueError("Empty or duplicate profiling request ID")
            ids.add(request_id)
            metrics = row["metrics"]
            p = metric(metrics, "usage_prompt_tokens", "tokens")
            c = metric(metrics, "usage_prompt_cache_read_tokens", "tokens")
            o = metric(metrics, "usage_completion_tokens", "tokens")
            first = metric(metrics, "time_to_first_token", "ms")
            latency = metric(metrics, "request_latency", "ms")
            if o == 0:
                raise ValueError("Successful request has zero completion tokens")
            if p == 0 or c > p or first > latency:
                raise ValueError("Inconsistent server usage or request latency")
            prompt += p
            cached += c
            output += o
            ttft.append(first)
            if o >= 2:
                tpot.append((latency - first) / (o - 1))
            if c == 0 and p >= PROMPT_BOUNDS[0]:
                cold[bisect_right(PROMPT_BOUNDS, p) - 1].append(first)

    success = len(ids)
    completed = success + failed
    if not success:
        raise ValueError("No successful profiling records")
    for name, observed, unit in [
        ("request_count", success, "requests"),
        ("completed_request_count", completed, "requests"),
        ("total_usage_prompt_tokens", prompt, "tokens"),
        ("total_usage_prompt_cache_read_tokens", cached, "tokens"),
        ("total_usage_completion_tokens", output, "tokens"),
    ]:
        if metric(summary, name, unit, "avg") != observed:
            raise ValueError(f"Record export disagrees with summary for {name}")

    credit_errors = failed - invalid_results
    sent, cancelled = phase_counts(phase_log, completed, exported_cancelled, credit_errors)
    upper = (*PROMPT_BOUNDS[1:], "inf")
    return {
        "gpus": GPUS,
        "duration_s": duration,
        "requests": {
            "sent": sent,
            "success": success,
            "failed": failed,
            "credit_errors": credit_errors if phase_log is not None else None,
            "invalid_inference_results": invalid_results,
            "completed": completed,
            "completed_success_rate": success / completed,
            "cancelled_in_export": exported_cancelled,
            "cancelled": cancelled,
            "success_rate_including_cancellations": (
                success / sent if sent is not None else None
            ),
        },
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "output_tokens": output,
        "cache_hit_rate": cached / prompt,
        "output_tokens_per_second_per_gpu": output / duration / GPUS,
        "ttft_ms": stats(ttft),
        "tpot_ms": stats(tpot),
        "zero_cached_ttft_ms": {
            f"[{lo},{hi})": stats(values) for lo, hi, values in zip(PROMPT_BOUNDS, upper, cold)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, help="AIPerf artifacts directory")
    parser.add_argument("--phase-log", type=Path, help="AgentX log with profiling phase totals")
    args = parser.parse_args()
    try:
        report = score(args.artifacts, args.phase_log)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (KeyError, TypeError, AttributeError, OverflowError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
