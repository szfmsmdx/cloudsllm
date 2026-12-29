"""B300 WIDE4 check. No SG or model needed.

Run this script with --library /path/to/_cloudsllm.so, either locally
(one logical query owner) or on eight bound workers (plus multicast).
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
MAX=524288
TOP=2048
WORK=65536

class Layout(ct.Structure):
    _fields_=[("pages",P),("lengths",P)]+[(x,I) for x in
              ("columns","batch","steps","rows","span","rank")]

def bind(path):
    ct.CDLL("libcuda.so.1",mode=ct.RTLD_GLOBAL)
    lib=ct.CDLL(str(path.resolve()))
    lib.index3_pack.argtypes=[Layout]+[P]*6+[I,P]
    lib.index3_score.argtypes=[Layout]+[P]*5
    lib.index3_select.argtypes=lib.index4_select.argtypes=[Layout,P,P,P,ct.c_size_t,P]
    lib.index4_available.restype=ct.c_bool
    lib.cloudsllm_select_workspace.argtypes=[I,I]
    lib.cloudsllm_select_workspace.restype=ct.c_size_t
    assert lib.index4_available(),"build with SHORTLIST_TOPK=1"
    return lib

def run(f,*args):
    rc=f(*args)
    if rc:raise RuntimeError((f.__name__,rc))

def barrier():
    torch.cuda.synchronize()
    dist.barrier()

def bench(*functions):
    events=[torch.cuda.Event(enable_timing=True) for _ in range(len(functions)+1)]
    times=[[] for _ in functions]
    for sample in range(6):
        order=list(range(len(functions)))
        if sample%2:order.reverse()
        for i,index in enumerate(order):
            events[i].record()
            functions[index]()
            functions[index]()
        events[-1].record()
        events[-1].synchronize()
        if sample>=2:
            for i,index in enumerate(order):
                times[index].append(round(events[i].elapsed_time(events[i+1])*500,3))
    return [round(median(series),3) for series in times]

def guarded(count,dtype,value):
    pad=256//torch.empty((),dtype=dtype).element_size()
    buf=torch.full((count+2*pad,),value,device="cuda",dtype=dtype)
    def check():
        assert (buf[:pad]==value).all() and (buf[-pad:]==value).all()
    return buf[pad:-pad],check

def trial(lib,p,t,rank,mc):
    n=t//8
    cols=(p+t+63)//64
    stride=(p+t+1023)//1024*128
    total=stride*8
    seed=torch.Generator(device="cuda").manual_seed(22317+p+t)
    def rand(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.bfloat16,generator=seed)
    pages=torch.randperm(cols,device="cuda",dtype=torch.int32,generator=seed)
    keys=rand(8,cols*8,128)
    q=rand(n,32,128)
    gate=rand(n,32)
    gate[0].zero_()
    q[-1,0].zero_()
    lengths=torch.tensor([p],device="cuda",dtype=torch.int32)
    def layout(peer,steps=t,lens=lengths):
        return Layout(pages.data_ptr(),lens.data_ptr(),cols,1,steps,cols*8,stride,peer)
    m=layout(rank)
    stream=torch.cuda.current_stream().cuda_stream
    panel=torch.empty((8,stride*132),device="cuda",dtype=torch.uint8)
    q8=torch.empty_like(q,dtype=torch.uint8)
    w=torch.empty_like(gate,dtype=torch.float32)
    def pack(peer,dst,mc_flag):
        run(lib.index3_pack,layout(peer),q.data_ptr(),gate.data_ptr(),keys[peer].data_ptr(),
            q8.data_ptr(),w.data_ptr(),dst,mc_flag,stream)
    for peer in range(8):pack(peer,panel[peer].data_ptr(),0)
    if mc:
        buf,handle=mc
        buf.fill_(133)
        barrier()
        pack(rank,handle.multicast_ptr,1)
        barrier()
        assert torch.equal(buf[:panel.numel()],panel.flatten()) and (buf[panel.numel():]==133).all()
    capacity=n*WORK
    legacy_size=max(capacity,lib.cloudsllm_select_workspace(n,stride))
    assert 0<lib.cloudsllm_select_workspace(n,stride)<=legacy_size
    scratch,check_work=guarded(capacity,torch.uint8,153)
    legacy=torch.empty(legacy_size,device="cuda",dtype=torch.uint8)
    ids,check_ids=guarded(n*TOP,torch.int64,-17)
    ids=ids.view(n,TOP)
    expected=torch.empty_like(ids)
    raw,check_logits=guarded(n*total,torch.float32,-99.)
    logits=raw.view(8,n,stride)
    def score():
        run(lib.index3_score,m,q8.data_ptr(),w.data_ptr(),panel.data_ptr(),logits.data_ptr(),stream)
    def pick():
        run(lib.index4_select,m,logits.data_ptr(),ids.data_ptr(),scratch.data_ptr(),capacity,stream)
    def stock():
        run(lib.index3_select,m,logits.data_ptr(),expected.data_ptr(),legacy.data_ptr(),legacy_size,stream)
    # Negative tests return before enqueuing any CUDA work.
    os.environ["CLOUDSLLM_WIDE4"]="0"
    try:
        assert lib.index3_score(m,q8.data_ptr(),w.data_ptr(),panel.data_ptr(),logits.data_ptr(),stream)==1
        assert lib.index4_select(m,logits.data_ptr(),ids.data_ptr(),scratch.data_ptr(),capacity,stream)==1
    finally:
        os.environ["CLOUDSLLM_WIDE4"]="1"
    bad=layout(rank)
    bad.span=MAX//8+128
    assert lib.index3_score(bad,q8.data_ptr(),w.data_ptr(),panel.data_ptr(),logits.data_ptr(),stream)==1
    assert lib.index4_select(m,logits.data_ptr(),ids.data_ptr(),scratch.data_ptr(),capacity-1,stream)==1
    score();pick();stock()
    assert torch.equal(ids,expected),(p,t,rank,"ID order")
    initial=ids.clone()
    # Independent 4096-row launches must produce exactly the same Q, gates,
    # and every logit, including causal -inf. Use the last 4096 physical
    # positions for pack so that the reference always fills the full K panel.
    last=lengths+t-4096
    qref=torch.empty_like(q8[:512])
    wref=torch.empty_like(w[:512])
    kref=torch.empty_like(panel[rank])
    ref=torch.empty((8,512,stride),device="cuda",dtype=torch.float32)
    logical=(torch.arange(8,device="cuda",dtype=torch.int32)[:,None]+
             8*torch.arange(stride,device="cuda",dtype=torch.int32)[None,:]).flatten()
    stop=torch.arange(n,device="cuda",dtype=torch.int32)+p+rank*n+1
    for base in range(0,n,512):
        rows=slice(base,base+512)
        run(lib.index3_pack,layout(rank,4096,last),q[rows].data_ptr(),gate[rows].data_ptr(),
            keys[rank].data_ptr(),qref.data_ptr(),wref.data_ptr(),kref.data_ptr(),0,stream)
        assert torch.equal(kref,panel[rank]) and torch.equal(qref,q8[rows]) and torch.equal(wref,w[rows])
        shifted=lengths+rank*(n-512)+base
        narrow=layout(rank,4096,shifted)
        run(lib.index3_score,narrow,qref.data_ptr(),wref.data_ptr(),panel.data_ptr(),ref.data_ptr(),stream)
        assert torch.equal(logits[:,rows],ref),(p,t,rank,base,"4096 reference")
        matrix=ref.transpose(0,1).contiguous().view(512,total)
        valid=logical[None,:]<stop[rows,None]
        assert torch.equal(valid,matrix.isfinite()) and torch.equal(~valid,matrix.isneginf())
        chose=ids[rows]
        assert ((chose>=-1)&(chose<total)).all()
        ordered=chose.sort(-1).values
        assert ((ordered[:,1:]>ordered[:,:-1])|(ordered[:,1:]==-1)).all()
        safe=chose.clamp_min(0)
        assert ((logical[safe]<stop[rows,None])|(chose==-1)).all()
        got=matrix.gather(1,safe).masked_fill_(chose<0,-torch.inf).sort(descending=True).values
        assert torch.equal(got,matrix.topk(TOP).values),(p,t,rank,base,"torch.topk")
        del valid,matrix
    score_us,stock_us,pick_us=bench(score,stock,pick)
    assert torch.equal(ids,initial) and torch.equal(ids,expected)
    check_logits();check_work();check_ids()
    words=scratch.view(torch.int32)
    counts=words[2*n:3*n]
    assert torch.equal(words[1:2*n:2].bool(),(counts<TOP)|(counts>7168))
    print(json.dumps(dict(past=p,t=t,rank=rank,mc=bool(mc),padded=total,
                          visible=int(stop.long().sum()),ordered_ids=ids.numel(),fp8_exact=True,
                          topk_exact=True,bytes=logits.nbytes,scratch=capacity,
                          short=int((counts<TOP).sum()),overflow=int((counts>7168).sum()),
                          score_us=score_us,stock_us=stock_us,pick_us=pick_us)),flush=True)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--library",type=Path,required=True)
    opts=ap.parse_args()
    tp=int(os.environ.get("WORLD_SIZE","1"))
    rank=int(os.environ.get("LOCAL_RANK","0"))
    assert tp in (1,8)
    torch.cuda.set_device(rank)
    lib=bind(opts.library)
    os.environ["CLOUDSLLM_WIDE4"]="1"
    mc=None
    if tp==8:
        dist.init_process_group("gloo",timeout=timedelta(seconds=90))
        from torch._C._distributed_c10d import _SymmetricMemory as S
        # Standalone panel + a guard, not the engine's shared FFN arena.
        alignment=2<<20
        size=(MAX*132+alignment)//alignment*alignment
        buf=S.empty_strided_p2p((size,),[1],torch.uint8,torch.device("cuda",rank),dist.group.WORLD.group_name)
        handle=S.rendezvous(buf)
        assert handle.multicast_ptr and handle.world_size==8
        mc=(buf,handle)
    with torch.cuda.stream(torch.cuda.Stream()):
        for t in (8192,16384):
            for p in (0,32768,131072,327680,MAX-t-1,MAX-t):
                faulthandler.dump_traceback_later(100,exit=True)
                trial(lib,p,t,rank if tp==8 or p==0 else 7,mc)
    if tp==8:
        barrier()
        dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()

if __name__=="__main__":main()
