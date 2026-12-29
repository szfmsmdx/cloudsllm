"""SCORE5 vs INDEX3, identical shuffled pages and DCP8 owners on B300."""
import argparse
import ctypes as ct
from datetime import timedelta
import faulthandler
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch.distributed as dist

sys.path.insert(0,str(Path(__file__).resolve().parent))
from index_wide4_check import Layout,MAX,TOP,WORK,bind,run,barrier,guarded

MC_BYTES=68<<20  # two disjoint arenas during alternating, unsynchronized pack timings

def paired(f,g,repeat=3):
    samples=[[],[]]
    events=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for i in range(10):
        order=[i%2,1-i%2]
        for j,which in enumerate(order):
            events[j].record()
            for _ in range(repeat):(f,g)[which]()
        events[-1].record()
        events[-1].synchronize()
        if i>=2:
            for j,which in enumerate(order):
                samples[which].append(round(events[j].elapsed_time(events[j+1])*1000/repeat,3))
    return [median(x) for x in samples],samples

def trial(lib,dg,rank,p,t,mc):
    n=t//8
    cols=(p+t+63)//64
    stride=(p+t+1023)//1024*128
    assert stride%256==0
    keys=stride*8
    size=keys*132
    seed=torch.Generator(device="cuda").manual_seed(12367+p+t)
    def rand(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.bfloat16,generator=seed)
    pages=torch.randperm(cols,device="cuda",dtype=torch.int32,generator=seed)
    k=rand(8,cols*8,128)
    q=rand(n,32,128)
    gate=rand(n,32)
    gate[0].zero_()
    q[-1,0].zero_()
    lengths=torch.tensor([p],device="cuda",dtype=torch.int32)
    def layout(peer):
        return Layout(pages.data_ptr(),lengths.data_ptr(),cols,1,t,cols*8,stride,peer)
    m=layout(rank)
    st=torch.cuda.current_stream().cuda_stream
    panels=[torch.empty(size,device="cuda",dtype=torch.uint8) for _ in range(2)]
    q8=[torch.empty_like(q,dtype=torch.uint8) for _ in range(2)]
    w=[torch.empty_like(gate,dtype=torch.float32) for _ in range(2)]
    def pack(i,peer=rank,use_mc=False):
        dst=mc[1].multicast_ptr+i*MC_BYTES if use_mc else panels[i].data_ptr()+(0 if i else peer*stride*132)
        run((lib.index3_pack,lib.index5_pack)[i],layout(peer),q.data_ptr(),gate.data_ptr(),
            k[peer].data_ptr(),q8[i].data_ptr(),w[i].data_ptr(),dst,int(use_mc),st)
    for i in range(2):
        for peer in range(8):pack(i,peer)
        if mc:
            buf=mc[0][i*MC_BYTES:(i+1)*MC_BYTES]
            buf.fill_(137)
            barrier()
            pack(i,rank,True)
            barrier()
            assert torch.equal(buf[:size],panels[i]) and (buf[size:]==137).all()
            barrier()
    tiled=panels[0].view(-1,128*132)
    assert torch.equal(tiled[:,:16384].reshape(-1),panels[1][:keys*128])
    assert torch.equal(tiled[:,16384:].reshape(-1),panels[1][keys*128:])
    assert torch.equal(q8[0],q8[1]) and torch.equal(w[0].view(torch.int32),w[1].view(torch.int32))
    pack_us,_=paired(lambda:pack(0,rank,bool(mc)),lambda:pack(1,rank,bool(mc)),12)
    if mc:barrier()
    a,check_a=guarded(n*keys,torch.float32,-1.)
    b,check_b=guarded(n*keys,torch.float32,-2.)
    ids=[torch.full((n,TOP),-7-i,device="cuda",dtype=torch.int64) for i in range(2)]
    scratch,check_s=guarded(n*WORK,torch.uint8,139)
    def score(i):
        run((lib.index3_score,dg.index5_score)[i],m,q8[i].data_ptr(),w[i].data_ptr(),
            panels[i].data_ptr(),(a,b)[i].data_ptr(),st)
    def both(i):
        score(i)
        run(lib.index4_select,m,(a,b)[i].data_ptr(),ids[i].data_ptr(),scratch.data_ptr(),n*WORK,st)
    bad=layout(rank)
    bad.span+=128
    assert dg.index5_score(bad,q8[1].data_ptr(),w[1].data_ptr(),
                           panels[1].data_ptr(),b.data_ptr(),st)==1
    assert lib.index5_pack(bad,q.data_ptr(),gate.data_ptr(),k[rank].data_ptr(),q8[1].data_ptr(),
                           w[1].data_ptr(),panels[1].data_ptr(),0,st)==1
    def check():
        assert torch.equal(a.view(torch.int32),b.view(torch.int32)),(p,t,rank,"score bits",
            int((a!=b).sum()),int((a.view(torch.int32)!=b.view(torch.int32)).sum()))
        assert torch.equal(*ids),(p,t,rank,"ordered IDs")
        check_a();check_b();check_s()
    both(0);both(1);check()
    if mc:barrier()
    timing,raw=paired(lambda:score(0),lambda:score(1))
    combined,raw_combined=paired(lambda:both(0),lambda:both(1))
    check()
    if mc:barrier()
    valid=n*(p+rank*n)+n*(n+1)//2
    print(json.dumps(dict(past=p,t=t,rank=rank,mc=bool(mc),padded=keys,
          scores=a.numel(),visible=valid,ordered_ids=ids[0].numel(),bits_exact=True,
          pack_us=pack_us,score_us=timing,score_pick_us=combined,
          raw_score=raw,raw_score_pick=raw_combined)),flush=True)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--library",type=Path,required=True)
    args=ap.parse_args()
    tp=int(os.environ.get("WORLD_SIZE","1"))
    rank=int(os.environ.get("LOCAL_RANK","0"))
    assert tp in (1,8)
    torch.cuda.set_device(rank)
    lib=bind(args.library)
    dg=ct.CDLL(str(args.library.resolve().with_name("score5.so")))
    dg.index5_score.argtypes=lib.index3_score.argtypes
    lib.index5_pack.argtypes=lib.index3_pack.argtypes
    os.environ["CLOUDSLLM_WIDE4"]="1"
    mc=None
    if tp==8:
        dist.init_process_group("gloo",timeout=timedelta(seconds=90))
        from torch._C._distributed_c10d import _SymmetricMemory as S
        size=2*MC_BYTES
        buf=S.empty_strided_p2p((size,),[1],torch.uint8,torch.device("cuda",rank),dist.group.WORLD.group_name)
        handle=S.rendezvous(buf)
        assert handle.multicast_ptr and handle.world_size==8
        mc=(buf,handle)
    with torch.cuda.stream(torch.cuda.Stream()):
        for t in (16384,8192,4096,2048):
            for p in (327680,131072,32768,0,MAX-t-1):
                faulthandler.dump_traceback_later(100,exit=True)
                trial(lib,dg,rank if tp==8 or p==0 else 7,p,t,mc)
    if tp==8:
        barrier()
        dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()

if __name__=="__main__":main()
