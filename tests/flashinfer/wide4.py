"""TP8 K31: isolate the 8K/16K front end with one real local expert shard.

From the engine root, launch eight local processes (one per GPU) as for
router3_check.py. Requires CLOUDSLLM_FI_LIB and CLOUDSLLM_FI_PACKAGE.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch.distributed as dist

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parent.parent)]
from bench import Adapter,check
from binding import Bridge,Run,MOE
from reference import Layer,metrics,H,E,K
from router3_check import native,fused_kernel,compare,rendezvous


def gate(x,layer,group,rank,fused):
    matrix=layer.tensor("gate.weight").cuda().float()
    bias=layer.tensor("gate.e_score_correction_bias").cuda()
    full=x.float() @ matrix.T
    wanted=native(full.clone(),bias)
    n=len(x)
    report=[]
    for parts in (4,8):
        m=n//parts
        start=(rank%parts)*m
        local=x.narrow(0,start,m).float() @ matrix.T
        delta=(local.view(torch.int32)!=full[start:start+m].view(torch.int32)).sum()
        ids,mix=fused(local,bias)
        diff=compare(native(local,bias),(ids,mix))
        if any(diff.values()):
            raise AssertionError(("router kernel changed local decisions",rank,n,parts,diff))
        allrows=group.gather(torch.cat((ids.float(),mix),1)).flatten(0,1)[:n]
        active=(allrows[:,:K].long().contiguous(),allrows[:,K:].contiguous())
        diff=compare(wanted,active)
        report.append(dict(parts=parts,local=m,projection_diff=int(delta),**diff))
        if any(diff.values()):
            raise AssertionError(("row-sharded projection changed decisions",rank,n,report))
    return *active,report


def invoke(bridge,adapter,arena,packed,rank,x,ids,mix,requested):
    n=len(x)
    assert n%requested==0
    q=torch.empty((n,H),device="cuda",dtype=torch.uint8)
    s=torch.empty((n,H//32),device="cuda",dtype=torch.uint8)
    encoded=torch.empty_like(ids,dtype=torch.int32)
    alpha=torch.full((E,),4.,device="cuda")
    beta=torch.full((E,),25.,device="cuda")
    # Poison the output region, and include a leading and trailing guard row.
    buf=torch.full((n+2,H),float("nan"),device="cuda",dtype=torch.bfloat16)
    y=buf[1:-1]
    a=Run(stream=torch.cuda.current_stream().cuda_stream,device=rank,
          arena=arena.data_ptr(),capacity=arena.numel(),tokens=requested,ep=rank//4,
          precision=2,route=1,deferred=0,tile=-1,tactic=-1,enable_pdl=0,
          alpha=alpha.data_ptr(),beta=beta.data_ptr())
    for key,value in zip(("w13","s13","w2","s2"),packed):
        setattr(a,key,value.data_ptr())
    fn=adapter.lib.fi_front4 if requested>4096 else adapter.lib.fi_front
    ptr=C.byref(a)
    def step():
        for t in range(0,n,requested):
            a.ids=encoded[t].data_ptr()
            a.mix=mix[t].data_ptr()
            a.xq=q[t].data_ptr()
            a.xs=s[t].data_ptr()
            a.out=y[t].data_ptr()
            check(adapter.lib.fi_routes(ids[t].data_ptr(),a.mix,ptr))
            check(fn(x[t].data_ptr(),H,ptr))
            bridge(a)
    os.environ["CLOUDSLLM_MX3_SHADOW"]="1"
    step()
    assert torch.equal(encoded,ids.int()) and torch.isfinite(y).all()
    assert torch.isnan(buf[0]).all() and torch.isnan(buf[-1]).all()
    os.environ["CLOUDSLLM_MX3_SHADOW"]="0"
    times=[]
    for _ in range(9):
        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return y,dict(rows=n,launch=requested,calls=n//requested,arena_used=a.used,
                  median_ms=median(times[2:]),per_call_ms=median(times[2:])*requested/n)


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",type=Path)
    ap.add_argument("--layer",type=int,default=1)
    ap.add_argument("--arena-mib",type=int,default=5120)
    ap.add_argument("--cap",type=int,choices=(4096,8192,16384),default=16384)
    opt=ap.parse_args()
    os.environ.update(CLOUDSLLM_WIDE4="1",CLOUDSLLM_MX3="1")
    group,rank=rendezvous()
    build=Path(os.environ["CLOUDSLLM_FI_LIB"])
    package=Path(os.environ["CLOUDSLLM_FI_PACKAGE"])
    bridge=Bridge(build,package/MOE,package/"cubins")
    adapter=Adapter(build)
    adapter.lib.fi_front4.argtypes=adapter.lib.fi_front.argtypes
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(8831)
        layer=Layer(opt.model,opt.layer)
        fused=fused_kernel()
        down=layer.tensor("routed_expert_down_proj.weight").cuda()
        packed=adapter.pack(layer.local(rank))
        arena=torch.empty(opt.arena_mib<<20,dtype=torch.uint8,device="cuda")
        for n in (8192,16384):
            hidden=torch.randn(n,7168,device="cuda",dtype=torch.bfloat16)
            group.broadcast(hidden)
            ids,mix,result=gate(hidden,layer,group,rank,fused)
            print(json.dumps(dict(event="gate4",rank=rank,rows=n,checks=result)),flush=True)
            latent=torch.mm(hidden,down.T,out_dtype=torch.float32)
            for cap in (4096,8192,16384):
                if cap>min(n,opt.cap):
                    continue
                y,stats=invoke(bridge,adapter,arena,packed,rank,latent,ids,mix,cap)
                if cap==4096:
                    gold=y
                delta=metrics(y,gold)
                print(json.dumps(dict(event="fi4",rank=rank,layer=opt.layer,
                                      **stats,vs_4096=delta),allow_nan=False),flush=True)
                if not delta["rel_L2"]<.005:
                    raise AssertionError(("FI split vs wide",rank,n,cap,delta))
        torch.cuda.synchronize()
        dist.barrier()
        if not rank:print("WIDE4 front: pass",flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
