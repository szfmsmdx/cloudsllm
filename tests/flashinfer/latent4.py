"""TP8 B300 microtest: real dense projection, MXFP8 and peer publication only.

Run from the engine root, using the native FLASHINFER=1 build in
CLOUDSLLM_FI_LIB and on PYTHONPATH. Supply the checkpoint directory.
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
from torch._C._distributed_c10d import _SymmetricMemory

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent),str(here.parent.parent)]
from bench import Adapter,check
from binding import Run
from reference import H,Layer,expand
from residual3_check import link
from tools.network_probe import rendezvous


def bench(group,graphs):
    # Each observation is the slowest rank in that round. Rotate ordering.
    events=[[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
             for _ in graphs] for _ in range(12)]
    torch.cuda.synchronize()
    dist.barrier()
    for i,row in enumerate(events):
        for j in range(len(graphs)):
            k=(i+(-j if i%2 else j))%len(graphs)
            a,b=row[k]
            a.record()
            for _ in range(8):
                graphs[k][0].replay()
            b.record()
    torch.cuda.synchronize()
    data=torch.tensor([[a.elapsed_time(b)*1000/8 for a,b in row] for row in events],
                      device="cuda")
    us=group.gather(data).amax(0).cpu().tolist()
    return dict(median_us=list(map(median,zip(*us))),us=us)


def fixture(api,gate,group,rank,buf,mc,x,down):
    n=len(x)
    m=n//8
    count=n*H
    size=count+count//32
    offset=m*H*rank
    stream=torch.cuda.current_stream().cuda_stream
    panel=buf.view(torch.uint8)
    def fence():
        check(gate.gate_trial(buf.data_ptr(),mc,16384,stream))
    def project(shard):
        return torch.mm(x.narrow(0,m*rank,m) if shard else x,down.T,out_dtype=torch.float32)
    def mx(v):
        q=torch.empty((n,H),device="cuda",dtype=torch.uint8)
        s=torch.empty((n,H//32),device="cuda",dtype=torch.uint8)
        args=Run(stream=stream,tokens=n,precision=2,xq=q.data_ptr(),xs=s.data_ptr())
        check(api.fi_front4(v.data_ptr(),H,C.byref(args)))
        return q,s
    def full():
        return mx(project(False))
    def fp32():
        return mx(group.gather(project(True)).view(n,H))
    def nccl():
        part=project(True)
        q=torch.empty((m,H),device="cuda",dtype=torch.uint8)
        s=torch.empty((m,H//32),device="cuda",dtype=torch.uint8)
        check(api.fi_latent4(part.data_ptr(),q.data_ptr(),s.data_ptr(),m,0,stream))
        return group.gather(q).view(n,H),group.gather(s).view(n,H//32)
    def nvls():
        part=project(True)
        out=torch.empty(size,dtype=torch.uint8,device="cuda")
        fence()
        check(api.fi_latent4(part.data_ptr(),mc+offset,mc+count+offset//32,m,1,stream))
        fence()
        out.copy_(panel[:size])
        fence()
        return out[:count].view(n,H),out[count:].view(n,H//32)

    # Poison the whole public area, including the already-live shared GEMM.
    panel[:6*count].fill_(0xa5)
    variants=[full,fp32,nccl,nvls]
    graphs=[]
    for call in variants:
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        dist.barrier()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            result=call()
        graphs.append((graph,result))
    accuracy=[]
    for changed in (False,True):
        if changed:
            x.neg_().mul_(.75)
        raw=project(False)
        shard=group.gather(project(True)).view(n,H)
        assert torch.isfinite(raw).all() and torch.isfinite(shard).all()
        ref=mx(raw)
        wanted=mx(shard)
        panel[:size].fill_(0xa5)
        for call,(graph,out) in zip(variants,graphs):
            graph.replay()
            target=ref if call is full else wanted
            for actual,expected in zip(out,target):
                if not torch.equal(actual,expected):
                    raise AssertionError((rank,n,call.__name__,actual.shape,
                                          int((actual!=expected).sum())))
        assert torch.all(panel[size:6*count]==0xa5),"overwrote shared or slot guard"
        def error(a,b):
            return float((a-b).norm()/b.norm().clamp_min(1.e-10))
        e_fp=error(shard,raw)
        e_mx=error(expand(*wanted),expand(*ref))
        accuracy.append(dict(changed=changed,transport_diff=0,fp32_rel=e_fp,mx_rel=e_mx,
                             fp32_diff=int((raw.view(torch.int32)!=shard.view(torch.int32)).sum()),
                             mx_diff=int((wanted[0]!=ref[0]).sum()),
                             scale_diff=int((wanted[1]!=ref[1]).sum())))
        if not (e_fp<.005 and e_mx<.005):
            raise AssertionError((rank,n,accuracy))
    return dict(rows=n,variants=[f.__name__ for f in variants],accuracy=accuracy,
                **bench(group,graphs))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--layers",type=int,nargs="+",default=[1,45,92])
    args=p.parse_args()
    # Own a single symmetric allocation and pass its two aliases to the
    # same rendezvous kernel as the integrated C++ path.
    os.environ.update(CLOUDSLLM_TAIL3="0",CLOUDSLLM_INDEX3="0",CLOUDSLLM_KDA3="0",
                      CLOUDSLLM_WIDE4="1",CLOUDSLLM_MX3="1",CLOUDSLLM_MX3_SHADOW="0")
    group,rank=rendezvous()
    build=Path(os.environ["CLOUDSLLM_FI_LIB"])
    api=Adapter(build).lib
    api.fi_front4.argtypes=api.fi_front.argtypes
    api.fi_latent4.argtypes=[C.c_void_p]*3+[C.c_int,C.c_int,C.c_void_p]
    gate=link(build)
    device=torch.device("cuda",rank)
    flags=16384*H*5
    buf=_SymmetricMemory.empty_strided_p2p((flags+(2<<19),),[1],torch.bfloat16,device,
                                           dist.group.WORLD.group_name)
    handle=_SymmetricMemory.rendezvous(buf)
    assert handle.multicast_ptr and handle.world_size==8
    buf[flags:].zero_()
    torch.cuda.synchronize()
    dist.barrier()
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(77111)
        for layer in args.layers:
            down=Layer(args.model,layer).tensor("routed_expert_down_proj.weight").cuda()
            for n in (8192,16384):
                x=torch.randn(n,7168,device=device,dtype=torch.bfloat16)
                group.broadcast(x)
                report=fixture(api,gate,group,rank,buf,handle.multicast_ptr,x,down)
                if not rank:
                    print(json.dumps(dict(event="latent4",layer=layer,**report),
                                     allow_nan=False),flush=True)
        torch.cuda.synchronize()
        dist.barrier()
        if not rank:
            print("LATENT4 transport: pass",flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
