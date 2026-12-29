"""Compare the real adapt.so::fi_front entry points, not a microkernel copy."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/"flashinfer"))
from binding import Run,check_signature

H=3584
SHAPES=(5,40,120,240,2048,4096)


def weight(model,layer):
    # Same pinned Kimi layer shard naming and header reader as router_check.
    from tools.weight_map import read_header
    path=model/f"model-{layer+1:05d}-of-000096.safetensors"
    key=f"language_model.model.layers.{layer}.block_sparse_moe.routed_expert_down_proj.weight"
    data=torch.from_file(str(path),size=path.stat().st_size,dtype=torch.uint8)
    entry=next(r for r in read_header(path) if r[0]==key)
    _,dtype,shape,offset,length=entry
    assert dtype=="BF16" and tuple(shape)==(H,7168)
    return data[offset:offset+length].view(torch.bfloat16).view(*shape).cuda()


def launch(lib,x,q,s,fast,audit=False):
    os.environ["CLOUDSLLM_MX3"]=str(int(fast))
    os.environ["CLOUDSLLM_MX3_SHADOW"]=str(int(audit))
    a=Run(stream=torch.cuda.current_stream().cuda_stream,tokens=x.size(0),
          device=torch.cuda.current_device(),precision=2,xq=q.data_ptr(),xs=s.data_ptr())
    rc=lib.fi_front(x.data_ptr(),x.stride(0),C.byref(a))
    if rc:raise RuntimeError(f"fi_front CUDA status={rc}, M={x.size(0)}, fast={fast}, shadow={audit}")


def check(lib,x,label,*,qoff=0,graph=False):
    m=x.size(0)
    qn,sn=m*H,m*(H//32)
    # Offset 32 preserves the candidate alignment. Nonzero qoff forces fallback.
    q0,s0=[torch.empty(n,dtype=torch.uint8,device="cuda") for n in (qn,sn)]
    a,b=[torch.full((n+96,),171,dtype=torch.uint8,device="cuda") for n in (qn,sn)]
    q,s=a.narrow(0,32+qoff,qn),b.narrow(0,32,sn)
    def compare():
        for kind,v,w in (("q",q,q0),("scale",s,s0)):
            if not torch.equal(v,w):
                i=int((v!=w).nonzero()[0,0])
                raise AssertionError((m,label,kind,i,int(v[i]),int(w[i])))
        assert all(z.eq(171).all() for z in (a[:32+qoff],a[32+qoff+qn:],b[:32],b[32+sn:]))
    launch(lib,x,q0,s0,False)
    launch(lib,x,q,s,True)
    compare()
    launch(lib,x,q,s,True,True)
    compare()
    if graph:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            launch(lib,x,q,s,True)
        x.neg_()
        launch(lib,x,q0,s0,False)
        q.fill_(239);s.fill_(239)
        g.replay()
        compare()
        x.neg_()


def edge(m):
    # Every E8 boundary, both neighbours, signed zero, subnormals, infinities
    # and isolated/mixed/all NaNs. Test both adjacent halves of each group.
    e=torch.arange(-126,128,dtype=torch.float32,device="cuda")
    a=1.75*torch.exp2(e)
    b=torch.nextafter(a,torch.zeros_like(a))
    c=torch.nextafter(a,torch.full_like(a,float("inf")))
    samples=torch.cat((a,b,c))
    x=torch.randn(m*112,32,device="cuda")
    x.div_(x.abs().amax(1,keepdim=True))
    x.mul_(samples.repeat((x.size(0)+len(samples)-1)//len(samples))[:x.size(0),None])
    x[:14].zero_()
    x[0,1::2]=-0.
    x[1].fill_(torch.finfo(torch.float32).max)
    x[2,::4]=torch.finfo(torch.float32).tiny
    x[3,::4]=2.**-149
    x[4:6,0]=float("inf")
    x[4:6,-1]=-float("inf")
    x[5,1::3]=float("nan")
    x[6,15]=float("nan")
    x[7,:16]=float("nan")
    x[8,16:]=float("nan")
    x[9].fill_(float("nan"))
    x[10].fill_(-float("nan"))
    x[11].view(torch.int32).fill_(0x7f800001) # signaling NaN
    x[12,0]=1.e-10
    x[13,0]=-1.e-30
    return x.view(m,H)


def bench(lib,x):
    graphs=[]
    q,s=[torch.empty(n,dtype=torch.uint8,device="cuda") for n in (x.numel(),x.numel()//32)]
    n=24
    for fast in (False,True):
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            for _ in range(n):launch(lib,x,q,s,fast)
        g.replay()
        graphs.append(g)
    times=[[],[]]
    for j in range(12):
        for i in ((0,1) if j%2 else (1,0)):
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            times[i].append(start.elapsed_time(end)*1000/n)
    return dict(m=x.size(0),native_us=statistics.median(times[0]),mx3_us=statistics.median(times[1]),
                wins=sum(b<a for a,b in zip(*times)),pairs=len(times[0]))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--bench",action="store_true")
    args=p.parse_args()
    rank=int(os.getenv("LOCAL_RANK","0"))
    layer=1+rank*13
    torch.cuda.set_device(rank)
    torch.manual_seed(22913+rank)
    lib=C.CDLL(str(Path(os.environ["CLOUDSLLM_FI_LIB"])/"adapt.so"))
    check_signature(lib.fi_adapt_signature)
    lib.fi_front.argtypes=[C.c_void_p,C.c_int,C.POINTER(Run)]
    lib.fi_front.restype=C.c_int
    timings=[]
    with torch.cuda.stream(torch.cuda.Stream()):
        w=weight(args.model,layer)
        for m in SHAPES:
            # Real BF16 down-projection of synthetic hidden states, FP32 output.
            hidden=torch.randn(m,7168,dtype=torch.bfloat16,device="cuda")
            x=torch.mm(hidden,w.t(),out_dtype=torch.float32)
            assert x.isfinite().all()
            check(lib,x,"projection",graph=True)
            check(lib,edge(m),"edge")
            for stride in (4480,6016):
                check(lib,torch.randn(m,stride,device="cuda")[:,-H:],"stride")
            if args.bench:timings.append(bench(lib,x))
        for m,stride,offset,qoff in ((1,H,0,0),(255,H,0,0),(240,H+1,0,0),
                                     (2048,H+8,1,0),(4096,H,0,1)):
            check(lib,torch.randn(m,stride,device="cuda")[:,offset:offset+H],"fallback",qoff=qoff)
        torch.cuda.synchronize()
    print(json.dumps(dict(mx3="pass",device=rank,layer=layer,byte_mismatches=0,
                          shapes=SHAPES,fallbacks=5,timings=timings)),flush=True)


if __name__=="__main__":
    main()
