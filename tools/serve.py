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
    parser.add_argument("--host-gib",type=int,default=0,
                        help="Per-rank pinned KV tier in GiB, zero disables")
    parser.add_argument("--host-checkpoints", type=int, default=0,
                        help="Extra KDA and draft snapshots within the host tier")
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
    rows = os.environ.get("CLOUDSLLM_DRAFT_GRAPH_ROWS", "0")
    if rows not in ("", "0", "5", "6", "5,6"):
        parser.error("CLOUDSLLM_DRAFT_GRAPH_ROWS must be 0, 5, 6 or 5,6")
    if rows not in ("", "0") and (args.graphs or not args.dp_draft):
        parser.error("Local proposal graphs require --dp-draft and --graphs 0")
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
    remaining = (args.host_gib << 30) - 59120648 * args.host_checkpoints
    if not 0 <= args.host_checkpoints <= 2048 or remaining < 0:
        raise ValueError("Host checkpoints exceed budget")
    if not 0 <= args.host_gib <= 230 or (args.host_gib and remaining // 159744 <= args.pages):
        raise ValueError("The enabled host tier must exceed GPU KV capacity, at most 230 GiB/rank")
    if len(os.fsencode(args.socket)) >= 108 or not args.socket.parent.is_dir():
        raise ValueError("Expected a short socket path in an existing private directory")
    if any(k.startswith("SGLANG_SIMULATE_ACC_") for k in os.environ):
        raise ValueError("Unset simulated acceptance variables")
    os.umask(0o077)
    group, rank = rendezvous()
    torch.set_num_threads(4)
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
        C.serve(net, draft, group, args.pages, args.host_gib, args.host_checkpoints,
                args.states, args.active,
                args.prefill_chunk, args.decode_interval, args.prefill_batch,
                args.dp_draft, args.graphs, str(args.socket))


if __name__ == "__main__":
    main()
