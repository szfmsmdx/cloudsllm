"""From the engine root: torchrun --master-addr=127.0.0.1 --nproc-per-node=8 tests/residual3_check.py BUILD_DIR."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import _SymmetricMemory

BF=torch.bfloat16
H,D=7168,3584
P,I=C.c_void_p,C.c_int
WIDE = os.getenv('CLOUDSLLM_WIDE4') == '1'


def link(folder):
    cuda=Path(os.getenv("CUDA_HOME","/usr/local/cuda"))
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/"trial.so"
        cmd=["g++","-std=c++20","-fPIC","-shared","-Iinclude","-I"+str(cuda/"include"),
             "tests/residual3_driver.cpp",*[str(folder/(k+".o")) for k in ("mix3","tail3","ops")],
             "-L"+str(cuda/"lib64"),"-lcudart","-o",str(lib)]
        subprocess.run(cmd,check=True)
        api=C.CDLL(str(lib))
    api.mix_trial.argtypes=[I,I,I]+8*[P]
    api.gate_trial.argtypes=[P,P,I,P]
    api.norm_trial.argtypes=api.finish_trial.argtypes=[P,P,I,P,P,I,I,P]
    return api


def checked(fn,*args):
    code=fn(*args)
    if code:
        raise RuntimeError(f"{fn.__name__} returned CUDA status {code}")


def error(actual,expected):
    assert actual.shape==expected.shape
    a,b=actual.float(),expected.float()
    return float((a-b).norm()/b.norm().clamp_min(1.e-8))


def attn(api,k,rows,s):
    def rand(*dims):
        return torch.randn(*dims,dtype=BF,device="cuda")
    x=rand(k,rows,H)
    q=rand(H).float()/H**.5
    g=rand(H)
    delta=rand(rows,H)
    out,ref,tap,gold,prefix=[torch.empty_like(delta) for _ in range(5)]
    ptrs=(P*k)(*(a.data_ptr() for a in x))
    record=[]
    for fuse in (False,True):
        def call():
            checked(api.mix_trial,1,rows,k,ptrs,q.data_ptr(),g.data_ptr(),out.data_ptr(),
                    tap.data_ptr(),delta.data_ptr() if fuse else None,prefix.data_ptr() if fuse else None,s)
        call()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            call()
        worst=[0.,0.]
        for change in (False,True):
            if change:
                x[-1].neg_()
                delta.mul_(.75)
            expected=x[-1]+delta if fuse else x[-1]
            old=(P*k)(*(a.data_ptr() for a in x[:-1]),expected.data_ptr())
            checked(api.mix_trial,0,rows,k,old,q.data_ptr(),g.data_ptr(),ref.data_ptr(),gold.data_ptr(),
                    None,None,s)
            for fn in (call,graph.replay):
                for z in (prefix,tap,out):
                    z.fill_(float("nan"))
                fn()
                if fuse:assert torch.equal(prefix,expected)
                if fn==call:
                    eager=[z.clone() for z in (out,tap)]
                else:
                    assert torch.equal(out,eager[0]) and torch.equal(tap,eager[1])
                e=error(out,ref),error(tap,gold)
                assert e[0]<.006 and e[1]<.003,(rows,k,fuse,e)
                worst=[max(a,b) for a,b in zip(worst,e)]
        record.append(dict(m=rows,k=k,fuse=fuse,relative=worst))
    return record


def tail(api,rank,s):
    nccl=dist.new_group(backend="nccl")
    device=torch.device("cuda",rank)
    cap=16384 if WIDE else 4096
    flags=cap*(2*H+D)
    buf=_SymmetricMemory.empty_strided_p2p((flags+(2<<19),),[1],BF,device,dist.group.WORLD.group_name)
    handle=_SymmetricMemory.rendezvous(buf)
    args=(buf.data_ptr(),handle.multicast_ptr,cap)
    assert args[1]
    buf[flags:].zero_()
    torch.cuda.synchronize()
    dist.barrier()
    stats=[]
    for m in ((2048,8192,16384,4096,2048) if WIDE else (2048,4096,2048)):
        torch.manual_seed(m)
        def rand(*dims):
            return torch.randn(*dims,dtype=BF,device=device)
        gamma=rand(D)
        weight=(rand(H,D).float()/D**.5).bfloat16()
        prefix=rand(m,H)
        torch.manual_seed(m+rank*3571)
        latent=torch.randn(m,D,device=device).bfloat16()
        shared=rand(m,H)
        reduced=latent.float()
        common=shared.float()
        dist.all_reduce(reduced,group=nccl)
        dist.all_reduce(common,group=nccl)
        x=reduced.bfloat16().float()
        ref=(x*torch.rsqrt(x.square().mean(-1,True)+1e-5)*gamma.float()).bfloat16()
        gold=(ref@weight.t()+common.bfloat16())+prefix
        local=torch.empty(m//8,D,device=device,dtype=BF)
        y=buf[cap*(H+D):][:m*H].view(m,H)
        for it in range(6):
            if rank==it:torch.cuda._sleep(100000)
            checked(api.gate_trial,*args,s)
            buf[:1024].fill_(float("nan"))
            checked(api.gate_trial,*args,s)
            buf[:m*D].copy_(latent.flatten())
            buf[m*D:m*(D+H)].copy_(shared.flatten())
            checked(api.norm_trial,*args,gamma.data_ptr(),local.data_ptr(),m,rank,s)
            proj=local@weight.t()
            checked(api.finish_trial,*args,proj.data_ptr(),prefix.data_ptr(),m,rank,s)
        replica=y.clone()
        dist.broadcast(replica,src=0,group=nccl)
        assert torch.equal(replica,y)
        e=error(y,gold)
        assert e<.008,(rank,m,e)
        stats.append(e)
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group(nccl)
    return stats


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("build",type=Path)
    args=p.parse_args()
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    assert dist.get_world_size()==8 and dist.get_rank()==rank
    torch.manual_seed(2119+rank)
    api=link(args.build)
    with torch.cuda.stream(torch.cuda.Stream()):
        stream=torch.cuda.current_stream().cuda_stream
        data=[]
        for m in ((4096,8192,16384) if WIDE else (1,40,240,149,297,2048,4096)):
            data+=attn(api,rank+2,m,stream)
        print(json.dumps({"mix3":data}),flush=True)
        record=tail(api,rank,stream)
        print(json.dumps({"tail3":record,"rank":rank}),flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
