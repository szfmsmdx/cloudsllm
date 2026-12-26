"""Bootstrap the C++ scheduling loop on exactly eight local CUDA ranks."""
import argparse
import os
from pathlib import Path
import time

import torch

from network_probe import C, checkpoint, rendezvous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--draft-index", required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--pages", type=int, default=159952)
    parser.add_argument("--states", type=int, default=240)
    parser.add_argument("--active", type=int, default=48)
    parser.add_argument("--prefill-chunk", type=int, default=2048)
    parser.add_argument("--decode-interval", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunked", action="store_true", help="Use 16-step MMA KDA prefill")
    parser.add_argument("--prefill-batch", type=int, default=4, help="Upper bound on requests per prefill")
    parser.add_argument("--dp-draft", action="store_true", help="Distribute draft rows across eight ranks")
    parser.add_argument("--graphs", type=int, default=0, help="Maximum capture shapes, zero disables")
    args = parser.parse_args()
    if args.graphs and os.environ.get("CLOUDSLLM_TIMELINE") == "1":
        parser.error("Per-layer events require eager execution")
    if args.graphs and os.environ.get("CLOUDSLLM_MOE_PROFILE") == "1":
        parser.error("Synchronous route diagnostics cannot run in a graph")
    if not 1 <= args.prefill_batch <= 48 or not 0 <= args.graphs <= 32:
        raise ValueError("Invalid prefill batch or graph count")
    if not 1 <= args.active <= 48 or not args.active <= args.states <= 240:
        raise ValueError("Invalid active/state capacity")
    if not 1 <= args.prefill_chunk <= 16384 or args.decode_interval < 1:
        raise ValueError("Invalid scheduling parameters")
    if not 16385 <= args.pages <= 1048576:
        raise ValueError("Invalid page capacity")
    if len(os.fsencode(args.socket)) >= 108 or not args.socket.parent.is_dir():
        raise ValueError("Expected a short socket path in an existing private directory")
    if any(k.startswith("SGLANG_SIMULATE_ACC_") for k in os.environ):
        raise ValueError("Unset simulated acceptance variables")
    os.umask(0o077)
    group, rank = rendezvous()
    torch.set_num_threads(4)
    if os.environ.get("CLOUDSLLM_TENSOR_GATE") == "1":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(args.seed)
        start = time.monotonic()
        weights = C.Weights(args.model, args.index, rank)
        net = C.Network(weights, group, 93)
        net.chunked(args.chunked)
        net.enable_paged(weights, args.pages, args.states)
        del weights
        draft = None
        if rank == 0 or args.dp_draft:
            draft_w = C.Weights(args.draft, args.draft_index, rank)
            draft = C.Draft(draft_w, net.embedding, net.head, args.states)
            del draft_w
        checkpoint(group, rank, start, "service_loaded")
        C.serve(net, draft, group, args.pages, args.states, args.active,
                args.prefill_chunk, args.decode_interval, args.prefill_batch,
                args.dp_draft, args.graphs, str(args.socket))


if __name__ == "__main__":
    main()
