"""Pitched KDA, continuation, dynamic slots and guards, no model startup.

PYTHONPATH=. python3 tests/kda3_check.py --library build/gpu/_cloudsllm.so --fi
Optional: --first-shard /model/model-00001-of-000096.safetensors
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
from statistics import median

import torch
from tools import kda
from tools.weight_map import read_header


def layer0(shard, rank):
    headers = {name: (dtype, start, count, shape)
               for name,dtype,shape,start,count in read_header(shard)}
    data = torch.from_file(str(shard), size=shard.stat().st_size, dtype=torch.uint8)

    def read(name):
        dtype, start, length, shape = headers["language_model.model.layers.0.self_attn."+name]
        return data[start:start+length].view({"BF16": kda.BF, "F32": kda.FP}[dtype]).view(shape)
    return kda.Shard(read, rank, 8, "cuda")


def rel(x, y):
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-30))


def same(x, y):
    assert torch.equal(x, y), (x.shape, int((x!=y).sum()), float((x.float()-y.float()).abs().max()))


def exercise(kernel, fi, layer):
    lib = kernel.lib
    native = lib.cloudsllm_kda_joint
    native.argtypes = [kda._Arguments,C.c_void_p,C.c_size_t,C.c_void_p]
    if fi:
        graph = lib.cloudsllm_kda3_fi
        graph.argtypes = [kda._Arguments,C.c_void_p]
    def rand(*dims):
        return torch.randn(*dims,device="cuda")
    init = kda.State(rand(6,12,128,128)*.03,rand(6,3,3,12,128).bfloat16())
    ref = init.clone()
    other = init.clone()
    accelerated = init.clone()
    stream = torch.cuda.current_stream().cuda_stream
    records = []
    for seq,t in [([3],2048), ([1],4096), ([3],4096), ([3],2048), ([4,0],1024),
                  ([3,4,0,2],1024), ([0,4,2,1],512), ([0],2048), ([2],4096)]:
        b = len(seq)
        slots = torch.tensor(seq,device="cuda",dtype=torch.int32)
        idle = [i for i in range(6) if i not in seq]
        if layer is not None:
            p=layer.params
            hidden=rand(b*t,7168).bfloat16()
            w=torch.cat([layer.qkvg,layer.fa,layer.beta,layer.beta.new_zeros(4,7168)])
            z=hidden@w.T
            f=z[:,6144:6272]@layer.fb.T
        else:
            p=kda.Parameters(rand(3,12,128,4)*.5, rand(12)*.3,rand(12,128)-5.,rand(128))
            z=rand(b*t,6288).bfloat16()
            f=rand(b*t,1536).bfloat16()
        def field(offset):
            return z[:,offset:offset+1536].contiguous().view(b,t,12,128)
        planar=kda.Projected(field(0),field(1536),field(3072),f.view(b,t,12,128),field(4608),
                             z[:,6272:6284].contiguous().view(b,t,12))
        expected=kernel.prefill(planar,p,ref,slots)
        n=lib.cloudsllm_kda_workspace(b,t,12)
        work=torch.empty(n,device='cuda',dtype=torch.uint8)
        bank=torch.full((b*t+2,1536),-9.,device='cuda',dtype=torch.bfloat16)
        def call(state,use_fi):
            output=bank[1:-1].view_as(expected)
            output.fill_(float("nan"))
            old=state.memory[idle]
            args=kda._Arguments(*(x.data_ptr() for x in
                    (z,z[:,1536:],z[:,3072:],f,z[:,4608:],z[:,6272:],*p,state.memory,state.history,output)),
                    None,b,t,12,slots.data_ptr())
            rc=graph(args,stream) if use_fi else native(args,work.data_ptr(),n,stream)
            assert not rc, ("KDA3",use_fi,rc)
            same(bank[0],torch.full_like(bank[0],-9.))
            same(bank[-1],bank[0])
            same(old,state.memory[idle])
            same(state.history,ref.history)
            assert torch.isfinite(output).all()
            return output
        actual=call(other,False)
        same(actual,expected)
        same(other.memory,ref.memory)
        if fi:
            use_fi=b==1
            y=call(accelerated,use_fi)
            ry,rs=rel(y,expected),rel(accelerated.memory[seq],ref.memory[seq])
            print("kda3",seq,t,"fi",use_fi,"out",ry,"state",rs,flush=True)
            # Relative to the same projections. Compare state only in active slots.
            assert ry < .012 and rs < .012, (seq,t,ry,rs)
            records.append([seq,t,ry,rs])
    print(json.dumps({"native_exact":True,"continuation":records}),flush=True)


def wide_check(kernel, layer):
    """One large FI call vs contiguous 4K FI chunks and the original native kernel."""
    graph = kernel.lib.cloudsllm_kda3_fi
    graph.argtypes = [kda._Arguments, C.c_void_p]
    def rand(*shape):
        return torch.randn(*shape, device="cuda")
    ref = kda.State(rand(6,12,128,128)*.03, rand(6,3,3,12,128).bfloat16())
    direct, sliced = ref.clone(), ref.clone()
    stream = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    if layer is not None:
        w = torch.cat([layer.qkvg,layer.fa,layer.beta,layer.beta.new_zeros(4,7168)])
    for slot, t in [(3,8192), (1,16384), (3,16384), (1,8192), (3,4096)]:
        ids = torch.tensor([slot],device="cuda",dtype=torch.int32)
        idle = [i for i in range(6) if i != slot]
        if layer is not None:
            p = layer.params
            z = rand(t,7168).bfloat16() @ w.T
            f = z[:,6144:6272] @ layer.fb.T
        else:
            p = kda.Parameters(rand(3,12,128,4)*.5,rand(12)*.3,rand(12,128)-5.,rand(128))
            z, f = rand(t,6288).bfloat16(), rand(t,1536).bfloat16()
        def field(offset):
            return z[:,offset:offset+1536].contiguous().view(1,t,12,128)
        planar = kda.Projected(field(0), field(1536), field(3072), f.view(1,t,12,128),
                               field(4608), z[:,6272:6284].contiguous().view(1,t,12))
        gold = kernel.prefill(planar,p,ref,ids).view(t,1536)
        del planar

        def args(state, output, chunk):
            return [kda._Arguments(*(v.data_ptr() for v in
                    (z[i:], z[i:,1536:], z[i:,3072:], f[i:], z[i:,4608:], z[i:,6272:],
                     *p, state.memory, state.history, output[i:])), None, 1, chunk, 12,
                    ids.data_ptr()) for i in range(0,t,chunk)]

        def run(calls, s):
            for a in calls:
                rc = graph(a, s.cuda_stream)
                assert rc == 0, (t, a.steps, rc)

        bank = torch.full((2,t+2,1536),-9.,device="cuda",dtype=torch.bfloat16)
        y, ys = bank[:,1:-1].fill_(float("nan")).unbind(0)
        full, parts = args(direct,y,t), args(sliced,ys,4096)
        saved = direct.memory[idle], sliced.memory[idle]
        # Disjoint user states, shared staging arena. The native event must
        # serialize these calls, not just successive calls of equal length.
        side.wait_stream(stream)
        run(full,stream)
        run(parts,side)
        stream.wait_stream(side)
        for i,state in enumerate((direct,sliced)):
            same(bank[i,0],torch.full_like(bank[i,0],-9.))
            same(bank[i,-1],bank[i,0])
            same(saved[i],state.memory[idle])
            same(state.history,ref.history)
        ry,rs = rel(y,gold),rel(direct.memory[slot],ref.memory[slot])
        dy,ds = rel(y,ys),rel(direct.memory[slot],sliced.memory[slot])
        assert max(ry,rs,dy,ds)<.012, (slot,t,ry,rs,dy,ds)
        report = dict(steps=t, slot=slot, real_weights=layer is not None,
                      native_rel=[ry,rs], split_rel=[dy,ds], split_bitwise=[
                          torch.equal(y,ys),torch.equal(direct.memory[slot],sliced.memory[slot])])
        if t>4096 and layer is not None:
            # Paired CUDA events: same initial nonzero state and cached
            # projections; exclude resets, projection GEMMs and output GEMM.
            bench = direct.clone()
            buf = torch.empty_like(y)
            calls = [args(bench,buf,c) for c in (t,4096)]
            events = [[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                       for _ in calls] for _ in range(10)]
            for i,row in enumerate(events):
                for k in (i%2,1-i%2):
                    bench.memory.copy_(direct.memory)
                    bench.history.copy_(direct.history)
                    row[k][0].record()
                    run(calls[k],stream)
                    row[k][1].record()
            stream.synchronize()
            us = [[a.elapsed_time(b)*1000 for a,b in row] for row in events[2:]]
            report.update(direct_us=median(r[0] for r in us), split_us=median(r[1] for r in us),
                          paired_us=us)
        print("KDA3 wide_check",json.dumps(report,allow_nan=False),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--library",type=Path,required=True)
    ap.add_argument("--fi",action="store_true")
    ap.add_argument("--first-shard",type=Path)
    ap.add_argument("--rank",type=int,default=7)
    args=ap.parse_args()
    kernel=kda.Cuda(args.library)
    if args.fi:
        from tools import kda_init3
        kda_init3.initialize(args.library)
    torch.manual_seed(58779+args.rank)
    torch.set_num_threads(2)
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        exercise(kernel,args.fi,None)
        layer=layer0(args.first_shard,args.rank) if args.first_shard else None
        if layer is not None:exercise(kernel,args.fi,layer)
        if args.fi and os.environ.get("CLOUDSLLM_WIDE4") == "1":
            wide_check(kernel,None)
            if layer is not None:wide_check(kernel,layer)
            print("KDA3 wide_check passed",flush=True)
    torch.cuda.synchronize()
