"""Check TP4 panel kernels on one visible GPU using local Kimi model shards."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--rank", type=int, choices=range(8), default=0)
    p.add_argument("--layers", type=int, nargs="+", default=[1, 45, 92])
    p.add_argument("--tokens", type=int, nargs="+", default=[2048, 4096])
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--json", type=Path, help="Save all event times to a new local file")
    args = p.parse_args()
    if not all(1 <= i <= 92 for i in args.layers):
        p.error("Expected layer indices 1..92")
    if not all(1 <= n <= 4096 for n in args.tokens) or not 1 <= args.repeats <= 1000:
        p.error("Expected 1..4096 tokens and 1..1000 timing iterations")
    if args.json and args.json.exists():
        p.error("Output already exists")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from moe_tp4 import compare

    # First stress all tile boundaries. Keep these synthetic routes separate
    # from the timing report, which uses the actual per-layer gate.
    compare(args.model_dir, args.library, 4096, args.rank, args.layers[0], True,
            repeats=1, boundaries=True)
    rows = []
    for layer in args.layers:
        for tokens in args.tokens:
            times = compare(args.model_dir, args.library, tokens, args.rank, layer, True,
                            repeats=args.repeats)
            rows.append(dict(layer=layer, rank=args.rank, tokens=tokens, samples_ms=times))
            ms = {mode: median(values) for mode, values in times.items()}
            print(f"checked layer={layer} tokens={tokens} fastest={min(ms, key=ms.get)} "
                  f"prefill_vs_wide={ms['wide']/ms['prefill']:.3f}x", flush=True)
    if args.json:
        with args.json.open("x") as out:
            json.dump(dict(input="synthetic_bf16", routing="checkpoint_gate", results=rows),
                      out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
