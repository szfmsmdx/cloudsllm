"""Byte-level WIDE4 local-KV regression. No model, no SG.

Run with --library /path/to/_cloudsllm.so. Eight rank-local processes
exercise NVLS; one process emulates all eight producers on a single GPU.
"""
import argparse
import ctypes as ct
from datetime import timedelta
import faulthandler
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

P,I=ct.c_void_p,ct.c_int
K,D,TILE=2048,576,256

class Layout(ct.Structure):
    _fields_=[("pages",P),("lengths",P)]+[(s,I) for s in
              ("columns","batch","steps","rows","span","rank")]

def bind(path):
    ct.CDLL("libcuda.so.1",mode=ct.RTLD_GLOBAL)
    lib=ct.CDLL(str(path.resolve()))
    lib.dcp4_publish.argtypes=[Layout,P,P,ct.c_size_t,I,P]
    lib.dcp6_publish.argtypes=[Layout,P,P,ct.c_size_t,P]
    lib.dcp4_gather.argtypes=[Layout,P,P,I,I,I,P,P,P,P]
    return lib

def call(fn,*a):
    rc=fn(*a)
    if rc:raise RuntimeError((fn.__name__,rc))

def barrier():
    torch.cuda.synchronize()
    dist.barrier()

def check(lib,p,t,rank,handle,buf):
    n=t//8
    total=p+t
    stride=(total+1023)//1024*128
    cols=(total+63)//64
    phys=cols+17
    size=stride*8*D
    stream=torch.cuda.current_stream().cuda_stream
    rng=torch.Generator(device="cuda").manual_seed(total+401)
    def rand(*shape):
        return torch.randint(0,256,shape,device="cuda",dtype=torch.uint8,generator=rng)
    # All finite E4M3 bit patterns, including negative zero.
    raw=rand(8,phys*8,D)
    raw.masked_fill_((raw&127)==127,0)
    pages=torch.randperm(phys,device="cuda",dtype=torch.int32,generator=rng)[:cols]
    lens=torch.tensor([p],device="cuda",dtype=torch.int32)
    def layout(owner,steps=t):
        return Layout(pages.data_ptr(),lens.data_ptr(),cols,1,steps,phys*8,stride,owner)
    m=layout(rank)
    panel=buf[:size].view(8,stride,D)
    ref=torch.zeros_like(panel)
    for owner in range(8):
        count=(total+7-owner)//8
        i=torch.arange(count,device="cuda")
        ref[owner,:count]=raw[owner,pages[i//8].long()*8+i%8]
    buf.fill_(141)
    dest=handle.multicast_ptr if handle else buf.data_ptr()
    args=(raw[rank].data_ptr(),dest)
    assert lib.dcp4_publish(m,*args,size-1,int(bool(handle)),stream)==1
    assert lib.dcp4_publish(layout(rank,4096),*args,size,int(bool(handle)),stream)==1
    if handle:
        barrier()
        call(lib.dcp4_publish,m,*args,size,1,stream)
        barrier()
    else:
        for peer in range(8):
            call(lib.dcp4_publish,layout(peer),raw[peer].data_ptr(),dest,size,0,stream)
    assert torch.equal(ref,panel) and (buf[size:]==141).all(),(rank,p,t,"page or guard")
    # KV6 is a multicast-only, wide SCORE5 branch. Check both rejection and
    # a warmed side stream consuming the shuffled, partially padded pages.
    assert lib.dcp6_publish(m,*args,size-1,stream)==1
    assert lib.dcp6_publish(layout(rank,4096),*args,size,stream)==1
    if stride%256:
        assert lib.dcp6_publish(m,*args,size,stream)==1
    capped=bool(handle and not stride%256)
    if capped:
        barrier()
        buf.fill_(223)
        barrier()
        side=torch.cuda.Stream(priority=-1)
        side.wait_stream(torch.cuda.current_stream())
        call(lib.dcp6_publish,m,*args,size,side.cuda_stream)
        torch.cuda.current_stream().wait_stream(side)
        barrier()
        assert torch.equal(ref,panel) and (buf[size:]==223).all(),(rank,p,t,"KV6 page or guard")
    # Mix recent and older keys. Keep the final position of the final tile
    # visible, introduce -1 even in long rows, and test causal short prefixes.
    row=torch.arange(n,device="cuda")[:,None]
    end=p+rank*n+row+1
    col=torch.arange(K,device="cuda")[None,:]
    pos=(end-1-col-(row%2==0)*(end//2))%end
    ids=(pos%8*stride+pos//8).masked_fill_((col>=end)|(col==31),-1).contiguous()
    voxels=TILE*K*D
    data=torch.full((voxels+256,),13579,device="cuda",dtype=torch.int16)
    actual=data[128:-128].view(torch.bfloat16).view(TILE,K,D)
    flag=torch.zeros(1,device="cuda",dtype=torch.int32)
    def invoke(base,gold=None,rows=TILE):
        call(lib.dcp4_gather,m,panel.data_ptr(),ids[base].data_ptr(),K,rank*n+base,rows,
             actual.data_ptr(),gold.data_ptr() if gold is not None else None,
             flag.data_ptr() if gold is not None else None,stream)
    for base in range(0,n,TILE):
        idx=ids[base:base+TILE]
        expect=ref.view(-1,D)[idx.clamp_min(0)]
        expect.masked_fill_(idx[:,:,None]<0,0)
        gold=expect.view(torch.float8_e4m3fn).to(torch.bfloat16)
        invoke(base,gold)
        assert not flag.item() and torch.equal(actual.view(torch.int16),gold.view(torch.int16))
        if base==0:
            # Force exactly one changed bit and require the audit to notice.
            gold.view(torch.int16)[0,31,3].bitwise_xor_(1)
            invoke(base,gold,3)
            assert flag.item()==1
            flag.zero_()
            gold.view(torch.int16)[0,31,3].bitwise_xor_(1)
        invoke(base)
        assert torch.equal(actual.view(torch.int16),gold.view(torch.int16)),(rank,p,t,base)
        del expect,gold
    assert (data[:128]==13579).all() and (data[-128:]==13579).all()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times=[]
    for _ in range(5):
        a.record()
        for base in range(0,n,TILE):invoke(base)
        b.record()
        b.synchronize()
        times.append(1000*a.elapsed_time(b))
    if handle:barrier()
    print(json.dumps(dict(past=p,t=t,rank=rank,multicast=bool(handle),padded=8*stride,
                          panel_bytes=size,bf16_bytes=n*K*D*2,ids=n*K,exact=True,kv6=capped,
                          audit_detected=True,gather_us=round(median(times[1:]),3))),flush=True)

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--library",type=Path,required=True)
    args=parser.parse_args()
    rank=int(os.environ.get("LOCAL_RANK","0"))
    world=int(os.environ.get("WORLD_SIZE","1"))
    assert world in (1,8)
    torch.cuda.set_device(rank)
    lib=bind(args.library)
    size=524288*D+(2<<20)
    handle=None
    if world==8:
        dist.init_process_group("gloo",timeout=timedelta(seconds=90))
        from torch._C._distributed_c10d import _SymmetricMemory as S
        buf=S.empty_strided_p2p((size,),[1],torch.uint8,torch.device("cuda",rank),
                                dist.group.WORLD.group_name)
        handle=S.rendezvous(buf)
        assert handle.multicast_ptr and handle.world_size==8
    else:buf=torch.empty(size,device="cuda",dtype=torch.uint8)
    with torch.cuda.stream(torch.cuda.Stream()):
        for t in (8192,16384):
            for p in (0,32769,131072,327680,524288-t-1,524288-t):
                faulthandler.dump_traceback_later(90,exit=True)
                check(lib,p,t,rank if world==8 or not p else 7,handle,buf)
    faulthandler.cancel_dump_traceback_later()
    if world==8:dist.destroy_process_group()

if __name__=="__main__":main()
