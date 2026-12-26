"""Standalone single-GPU benchmark for Kimi EP2xTP4, not a serving measurement."""
import argparse
import ctypes as C
import json
import copy
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from binding import Bridge, Run, MOE, QUANT, check_signature
from reference import Layer, E, I, H, K, expected, expand, metrics, reorder, quantize


def emit(kind, **fields):
    print(json.dumps({"event": kind, **fields}, sort_keys=True, allow_nan=False), flush=True)


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA runtime error {rc}")


class Adapter:
    def __init__(self, directory):
        self.lib = C.CDLL(str(directory.resolve()/"adapt.so"))
        check_signature(self.lib.fi_adapt_signature)
        self.lib.fi_routes.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(Run)]
        self.lib.fi_pack.argtypes = [C.c_void_p]*6 + [C.c_int,C.c_void_p]
        self.lib.fi_reduce.argtypes = [C.POINTER(Run),C.c_void_p]
        self.lib.fi_front.argtypes = [C.c_void_p,C.c_int,C.POINTER(Run)]

    def pack(self, raw):
        start = perf_counter()
        packed = tuple(torch.empty(shape, device="cuda", dtype=torch.uint8) for shape in (
            (E,2*I,H//2), (E,2*I,H//32), (E,H,I//2), (E,H,I//32)))
        for begin in range(0,E,16):
            check(self.lib.fi_pack(*(t[begin].data_ptr() for t in (*raw,*packed)),16,
                                   torch.cuda.current_stream().cuda_stream))
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        idx = [0, 15, 16, E-1]
        w13,w2 = reorder(raw[0][idx],2)
        s13,s2 = reorder(raw[1][idx],32)
        for got, want in zip(packed, (w13,s13,w2,s2)):
            if not torch.equal(got[idx], want):
                raise AssertionError("incorrect FC1/FC2 layout")
        emit("packed", wall_ms=elapsed*1000)
        return packed


def timings(step, iterations):
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations + 1)]
    for event in events:
        event.record()
    events[-1].synchronize()
    wall = perf_counter()
    events[0].record()
    for e in events[1:]:
        step()
        e.record()
    events[-1].synchronize()
    elapsed = (perf_counter() - wall)*1e3/iterations
    samples = [a.elapsed_time(b) for a,b in zip(events, events[1:])]
    return dict(n=iterations, median_ms=median(samples), mean_ms=mean(samples), host_mean_ms=elapsed)


def choices(pairs, budget):
    # Sample across tile counts, not only the first tile in the sorted list.
    per_tile = {}
    for tile, tactic in pairs:
        per_tile.setdefault(tile, []).append(tactic)
    result = []
    while budget > 0 and any(per_tile.values()):
        for tile, options in per_tile.items():
            if options and budget > 0:
                result.append((tile,options.pop(len(options)//2)))
                budget -= 1
    return result


def compare(options, bridge, adapter, arena, raw, packed, inputs, rank, tokens, mode):
    requested = mode
    if mode == "k31":
        options = copy.copy(options)
        mode = "front"
        options.route = "packed" if tokens <= 64 else "fp32"
        options.deferred = tokens * H * 2 <= 512 * 1024
    x, ids, mix = (val[:tokens].contiguous() for val in inputs)
    if options.fixture:
        # Exact EP boundary, all-local and all-remote tokens with no repeated ids.
        starts = (0,E-K//2,E,2*E-K)
        ids = (torch.tensor(starts,device="cuda",dtype=torch.int32)[torch.arange(tokens,device="cuda")%4,None]
               + torch.arange(K,device="cuda",dtype=torch.int32))
    ids_orig = ids.clone()
    mix_orig = mix if options.route == "fp32" else mix.bfloat16()
    if options.route == "packed":
        ids = (ids << 16) | (mix_orig.view(torch.int16).int() & 65535)
        mix_arg = torch.empty_like(mix_orig)
    else:
        mix_arg = mix_orig.clone()
    ids_arg = ids.clone() if options.preencoded else ids.roll(1,dims=1)
    source_ids = ids_orig.long().contiguous()
    source_mix = mix.clone()
    if options.route == "fp32":
        mix_arg = source_mix
    if mode == "front":
        padded = torch.empty(tokens,H+128,dtype=x.dtype,device=x.device)
        padded[:,:H].copy_(x)
        x = padded[:,:H]
    xbf = x.bfloat16().contiguous()
    xq = torch.empty(x.shape,dtype=torch.uint8,device=x.device)
    xs = torch.empty(tokens,112,dtype=torch.uint8,device="cuda")
    alpha = torch.full((E,),4.,device="cuda")
    beta = torch.full((E,),25.,device="cuda")
    out = torch.full_like(xbf,float("nan"))
    result = torch.full((tokens,H),float("nan"),device=x.device,dtype=torch.float32)
    precision = {"bf16":0,"mxfp8":1,"front":2}[mode]
    route = {"bf16":0,"fp32":1,"packed":2}[options.route]
    args = Run(stream=torch.cuda.current_stream().cuda_stream, device=torch.cuda.current_device(),
               arena=arena.data_ptr(),capacity=arena.numel(), tokens=tokens, ep=rank//4,
               precision=precision, route=route, deferred=int(options.deferred),
               tile=-1,tactic=-1,enable_pdl=int(options.pdl))
    for field,tensor in zip("ids mix x xq xs w13 s13 w2 s2 alpha beta out".split(),
                            (ids_arg, mix_arg, xbf, xq, xs, *packed, alpha, beta, out)):
        setattr(args,field,tensor.data_ptr())

    def step():
        if not options.preencoded:
            check(adapter.lib.fi_routes(source_ids.data_ptr(),source_mix.data_ptr(),C.byref(args)))
        if precision == 2:
            check(adapter.lib.fi_front(x.data_ptr(),x.stride(0),C.byref(args)))
        bridge(args)
        if args.deferred:
            check(adapter.lib.fi_reduce(C.byref(args), result.data_ptr()))

    desc = dict(rank=rank,tokens=tokens,precision=mode,profile=requested,route=options.route,
                deferred=options.deferred,pdl=options.pdl,layer=options.layer,
                include_route_encoding=not options.preencoded)
    torch.cuda.synchronize()
    start = perf_counter()
    step()
    torch.cuda.synchronize()
    emit("first_call", **desc,wall_ms=(perf_counter()-start)*1000,arena_used=args.used)
    if not torch.equal(ids,ids_arg) or not torch.equal(mix_orig,mix_arg):
        raise AssertionError("routing input changed or BF16 decode mismatch")
    first = result.clone() if options.deferred else out.float()
    rows = min(options.verify_rows,tokens)
    if precision:
        effective = expand(xq[:rows], xs[:rows])
        ref_x = x[:rows] if precision==2 else xbf[:rows].float()
        converted = expand(*quantize(ref_x))
        diff = metrics(effective,converted)
        emit("input_quantization", **desc, **diff)
        if not diff["rel_L2"] < .005:
            raise AssertionError("linear MXFP8 group scale mismatch")
    else:
        effective = xbf[:rows].float()
    golden, ideal = expected(raw,x[:rows],effective,ids_orig[:rows],mix_orig[:rows],rank,precision!=0)
    estimate = first[:rows].clone()
    errors = metrics(estimate,golden)
    emit("accuracy",**desc,test_rows=rows,vs_expected=errors,vs_unrounded=metrics(estimate,ideal))
    limit = .03 if precision else .01
    if not errors["rel_L2"] <= limit or not torch.isfinite(first).all().item():
        raise AssertionError(f"unexpected error vs matched reference, threshold {limit}")
    # Compare BF16 FI finalize and FP32 weighted reduction of the deferred result.
    args.deferred ^= 1
    step()
    args.deferred ^= 1
    gap = metrics(result,out)
    emit("finalize_gap",**desc,**gap)
    if not gap["rel_L2"] < .005:
        raise AssertionError("deferred reduction and FI finalize disagree")

    # No global route belongs to this EP group. Reuse dirty workspace and outputs.
    remote = torch.arange(K,device="cuda",dtype=torch.int32) + (1-rank//4)*E
    def set_remote():
        source_ids.copy_(remote)
        if options.preencoded:
            ids_arg.copy_((remote << 16) | (ids & 0xffff) if route == 2 else remote)

    def restore():
        source_ids.copy_(ids_orig)
        if options.preencoded:
            ids_arg.copy_(ids)

    set_remote()
    (result if options.deferred else out).fill_(float("nan"))
    step()
    if torch.count_nonzero(result if options.deferred else out).item():
        raise AssertionError("all-remote output should be zero")
    restore()
    step()
    got = result if options.deferred else out
    if not metrics(got, first)["rel_L2"] <= .00001:
        raise AssertionError("unstable result after all-remote replay")

    default = timings(step,options.repeats)
    emit("default",**desc,**default,tile=-1,tactic=-1,arena_used=args.used)
    if options.tune:
        pairs = bridge.configs(tokens,precision)
        candidates = choices(pairs,options.tune)
        emit("tactic_count",**desc,valid=len(pairs),tested=len(candidates))
        best = (default["median_ms"], -1, -1)
        for args.tile,args.tactic in candidates:
            step()
            score = metrics(got[:rows],golden)["rel_L2"]
            if not score <= limit or not torch.isfinite(got).all().item():
                raise AssertionError(f"incorrect tactic {args.tile}/{args.tactic} rel={score}")
            sample = timings(step,min(5,options.repeats))
            best = min(best, (sample["median_ms"],args.tile,args.tactic))
        _,args.tile,args.tactic=best
        emit("recheck",**desc,**timings(step,options.repeats),tile=args.tile,tactic=args.tactic,
             arena_used=args.used)
    if options.graph:
        step()
        eager = got.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            step()
        set_remote()
        got.fill_(float("nan"))
        graph.replay()
        if torch.count_nonzero(got).item():
            raise AssertionError("graph replay read stale expert IDs")
        restore()
        graph.replay()
        if not torch.equal(got,eager):
            raise AssertionError("graph replay differs after recovering original routing")
        emit("graph",**desc,**timings(graph.replay,options.repeats),tile=args.tile,tactic=args.tactic)
    return torch.stack([estimate,golden,ideal])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("--build",type=Path,default=Path("build/gpu/flashinfer"))
    p.add_argument("--model",type=Path, help="Kimi directory, synthetic if omitted")
    p.add_argument("--layer",type=int,default=1,choices=range(1,93),metavar="1..92")
    p.add_argument("--rank",type=int,default=0,choices=range(8))
    p.add_argument("--all-ranks",action="store_true",help="emulate EP2xTP4 sum sequentially on one GPU")
    p.add_argument("--tokens",type=int,nargs="+",default=[5,240,2048])
    p.add_argument("--precision",choices=["mxfp8","front","bf16","k31"],nargs="+",default=["k31"])
    p.add_argument("--route",choices=["packed","bf16","fp32"],default="packed")
    p.add_argument("--deferred",action="store_true",help="time deferred FP32 combine instead of FI BF16")
    p.add_argument("--fixture",action="store_true",help="force global expert IDs near EP boundaries")
    p.add_argument("--pdl",action="store_true")
    p.add_argument("--graph",action="store_true",help="capture and replay with changed global routes")
    p.add_argument("--preencoded",action="store_true",help="exclude native route conversion from timer")
    p.add_argument("--verify-rows",type=int,default=3)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--tune",type=int,default=0,help="number of extra tactics to sample per shape")
    p.add_argument("--arena-mib",type=int,default=2048)
    options = p.parse_args()
    if not all(1 <= t <= 8192 for t in options.tokens) or min(options.verify_rows, options.repeats, options.arena_mib) < 1:
        p.error("expected 1..8192 tokens, positive rows/repeats/arena")
    if len(set(options.tokens)) != len(options.tokens) or len(set(options.precision)) != len(options.precision):
        p.error("duplicate shapes or precisions")
    if "k31" in options.precision and (options.route!="packed" or options.deferred):
        p.error("k31 selects route and reduction by token count, omit --route and --deferred")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (10,3):
        p.error("expected one visible B300, sm_103")
    with torch.cuda.stream(torch.cuda.Stream()):
        execute(options)


def execute(options):
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    start=perf_counter()
    bridge = Bridge(options.build, options.package/MOE, options.package/"cubins",
                    options.package/QUANT if "mxfp8" in options.precision else None)
    adapter = Adapter(options.build)
    emit("open",wall_ms=(perf_counter()-start)*1000,
         weights="checkpoint" if options.model else "synthetic",inputs="synthetic",
         routing="boundary" if options.fixture else "checkpoint" if options.model else "synthetic")
    arena = torch.empty(options.arena_mib*2**20,device="cuda",dtype=torch.uint8)
    layer = Layer(options.model,options.layer)
    inputs = layer.inputs(max(options.tokens))
    totals = {}
    for rank in range(8) if options.all_ranks else [options.rank]:
        start=perf_counter()
        raw = layer.local(rank)
        torch.cuda.synchronize()
        emit("shard_ready",rank=rank,wall_ms=(perf_counter()-start)*1000)
        packed = adapter.pack(raw)
        for t in options.tokens:
            for mode in options.precision:
                data = compare(options,bridge,adapter,arena,raw,packed,inputs,rank,t,mode)
                totals[t,mode] = totals.get((t,mode),0) + data
        del packed,raw
    if options.all_ranks:
        for (t,mode),(got,want,high) in totals.items():
            errors=metrics(got,want)
            emit("simulated_fp32_sum",tokens=t,precision=mode,vs_expected=errors,
                 vs_unrounded=metrics(got,high),test_rows=min(t,options.verify_rows))
            if errors["rel_L2"] > (.01 if mode == "bf16" else .03):
                raise AssertionError("eight-part sum mismatch")


if __name__ == "__main__":
    main()
