"""Validate SM103a indexer from the built engine, with SG as an offline oracle.

python3 tests/index3_check.py --library .../_cloudsllm.so
torchrun --standalone --nproc-per-node=8 tests/index3_check.py --library .../_cloudsllm.so
The first command reconstructs all key senders locally. The second also
checks every byte sent by multicast against the independently packed panel.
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
from deep_gemm import fp8_mqa_logits
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import fused_store_index_k_cache
from sglang.kernels.ops.quantization.act_quant_triton import act_quant

P,I=ct.c_void_p,ct.c_int
class Layout(ct.Structure):
    _fields_=[("pages",P),("lengths",P)]+[(x,I) for x in
              ("columns","batch","steps","rows","span","rank")]

def call(f,*args):
    status=f(*args)
    if status:raise RuntimeError(f"{f.__name__}: status={status}")

def time_us(fn):
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    raw=[]
    for i in range(9):
        a.record()
        for _ in range(3):fn()
        b.record()
        b.synchronize()
        if i:raw.append(1000*a.elapsed_time(b)/3)
    return round(median(raw),3)

def barrier():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()

def trial(lib,past,t,rank,mc):
    def progress(label):
        if not past:
            torch.cuda.synchronize()
            print(f"index3 rank={rank} {label}",flush=True)
    progress("begin")
    n=t//8
    physical_cols=(past+t+63)//64
    stride=((physical_cols*8+127)//128)*128
    span=stride*8
    dg=torch.Generator(device="cuda").manual_seed(58111+past+t)
    def normal(*dims):
        return torch.randn(dims,device="cuda",dtype=torch.bfloat16,generator=dg)
    pages=torch.randperm(physical_cols,device="cuda",dtype=torch.int32,generator=dg)
    lens=torch.tensor([past],device="cuda",dtype=torch.int32)
    keys=normal(span,128)
    kbuf=torch.full((8,physical_cols*8,128),float("nan"),device="cuda",dtype=torch.bfloat16)
    cols=torch.arange(physical_cols*8,device="cuda")
    slot=pages[cols//8].long()*8+cols%8
    kbuf[:,slot]=keys[:physical_cols*64].view(-1,8,128).transpose(0,1)
    q=normal(n,32,128)
    gate=normal(n,32)
    # Force a plateau and exercise full-row fallback, including an
    # insufficient-key row in the short first chunk.
    gate[0].zero_()
    q[1,0].zero_()
    def layout(peer):
        return Layout(pages.data_ptr(),lens.data_ptr(),physical_cols,1,t,physical_cols*8,stride,peer)
    m=layout(rank)
    s=torch.cuda.current_stream().cuda_stream
    panel=torch.empty((8,stride*132),device="cuda",dtype=torch.uint8)
    q8=torch.empty_like(q,dtype=torch.uint8)
    w=torch.empty_like(gate,dtype=torch.float32)
    def pack(peer,dest,multicast):
        call(lib.index3_pack,layout(peer),q.data_ptr(),gate.data_ptr(),kbuf[peer].data_ptr(),
             q8.data_ptr(),w.data_ptr(),dest,multicast,s)
    for peer in range(8):pack(peer,panel[peer].data_ptr(),0)
    progress("local pack")
    if mc:
        buf,handle=mc
        buf.fill_(137)
        barrier()
        pack(rank,handle.multicast_ptr,1)
        barrier()
        assert torch.equal(buf[:panel.numel()],panel.flatten())
        assert (buf[panel.numel():]==137).all()
        progress("multicast")
    qref,qs=act_quant(q,128,"ue8m0")
    wref=(gate*32**-.5).float()*qs.squeeze(-1)*128**-.5
    assert torch.equal(q8,qref.view(torch.uint8)) and torch.equal(w,wref)
    sg_cache=torch.empty((span//64,8448),device="cuda",dtype=torch.uint8)
    fused_store_index_k_cache(keys,sg_cache,torch.arange(span,device="cuda"),64)
    k8=sg_cache[:,:8192].contiguous().view(span,128)
    scales=sg_cache[:,8192:].contiguous().view(torch.float32).flatten()
    tiled=panel.view(-1,132*128)
    packed=tiled[:,:16384].reshape(8,stride,128).transpose(0,1).reshape(span,128)
    factors=tiled[:,16384:].contiguous().view(torch.float32).view(8,stride).T.flatten()
    assert torch.equal(k8[:past+t],packed[:past+t])
    assert torch.equal(scales[:past+t],factors[:past+t])
    progress("SG quant")
    start=torch.zeros(n,device="cuda",dtype=torch.int32)
    stop=torch.arange(n,device="cuda",dtype=torch.int32)+past+rank*n+1
    ref=fp8_mqa_logits(qref,(k8.view(torch.float8_e4m3fn),scales),wref,start,stop,clean_logits=False)
    ref.masked_fill_(torch.arange(span,device="cuda")[None,:]>=stop[:,None],-torch.inf)
    progress("DG reference")
    logits=torch.empty((8,n,stride),device="cuda",dtype=torch.float32)
    def score():
        call(lib.index3_score,m,q8.data_ptr(),w.data_ptr(),panel.data_ptr(),logits.data_ptr(),s)
    score()
    progress("native score")
    actual=logits.permute(1,2,0).reshape(n,span)
    assert torch.equal(actual,ref),(past,t,rank,"scores",int((actual!=ref).sum()))
    size=max(n*65536,int(lib.cloudsllm_select_workspace(n,stride)))
    work=torch.full((size+512,),71,device="cuda",dtype=torch.uint8)
    ids=torch.empty((n,2048),device="cuda",dtype=torch.long)
    def pick():
        call(lib.index3_select,m,logits.data_ptr(),ids.data_ptr(),work.data_ptr()+256,size,s)
    pick()
    progress("native select")
    initial=ids.clone()
    score_us=time_us(score)
    progress("repeated score")
    select_us=time_us(pick)
    progress("repeated select")
    assert torch.equal(ids,initial)
    extra={}
    if lib.index4_available():
        def adaptive():
            call(lib.index4_select,m,logits.data_ptr(),ids.data_ptr(),work.data_ptr()+256,size,s)
        ids.fill_(-9)
        adaptive()
        assert torch.equal(ids,initial),(past,t,rank,"adaptive ID order")
        extra["adaptive_us"]=time_us(adaptive)
        assert torch.equal(ids,initial)
        words=work[256:-256].view(torch.int32)
        counts=words[2*n:3*n]
        assert torch.equal(words[1:2*n:2].bool(),(counts<2048)|(counts>7168))
        extra.update(ordered_exact=True,short=int((counts<2048).sum()),overflow=int((counts>7168).sum()))
    assert (work[:256]==71).all() and (work[-256:]==71).all()
    valid=ids>=0
    logical=ids.clamp_min(0)%stride*8+ids.clamp_min(0)//stride
    assert ((logical<stop[:,None]) | ~valid).all() and (ids>=-1).all() and (ids<span).all()
    unique=logical.masked_fill(~valid,-1).sort(dim=1).values
    assert ((unique[:,1:]!=unique[:,:-1]) | (unique[:,1:]==-1)).all()
    got=ref.gather(1,logical).masked_fill_(~valid,-torch.inf).sort(dim=1,descending=True).values
    assert torch.equal(got,ref.topk(2048).values),(past,t,rank,"bad ID")
    # Same address arithmetic as dcp::gather; sample 4 rows of the actual
    # shuffled BF16 pages, not a second copy in logical order.
    sample=torch.arange(0,n,n//4,device="cuda")
    loc=logical[sample]
    which=valid[sample]
    loaded=kbuf[loc%8,pages[loc//64].long()*8+(loc//8)%8]
    assert torch.equal(loaded[which],keys[loc[which]])
    print(json.dumps(dict(past=past,t=t,rank=rank,checked=int(stop.long().sum()),fp8_exact=True,
                          topk_exact=True,mc=bool(mc),score_us=score_us,topk_us=select_us,**extra)),flush=True)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--library",type=Path,required=True)
    args=ap.parse_args()
    tp=int(os.environ.get("WORLD_SIZE","1"))
    assert tp in (1,8)
    rank=int(os.environ.get("LOCAL_RANK","0"))
    torch.cuda.set_device(rank)
    faulthandler.dump_traceback_later(70,exit=True)
    ct.CDLL("libcuda.so.1",mode=ct.RTLD_GLOBAL)
    lib=ct.CDLL(str(args.library.resolve()))
    lib.index3_pack.argtypes=[Layout]+[P]*6+[I,P]
    lib.index3_score.argtypes=[Layout]+[P]*5
    lib.index3_select.argtypes=[Layout,P,P,P,ct.c_size_t,P]
    lib.index4_available.argtypes=[]
    lib.index4_available.restype=ct.c_bool
    lib.index4_select.argtypes=lib.index3_select.argtypes
    lib.cloudsllm_select_workspace.argtypes=[I,I]
    lib.cloudsllm_select_workspace.restype=ct.c_size_t
    mc=None
    if tp==8:
        # All communication under test is multicast; use a CPU barrier,
        # independent of GPU progress, to isolate per-rank failures.
        dist.init_process_group("gloo",timeout=timedelta(seconds=60))
        host=dist.group.WORLD
        from torch._C._distributed_c10d import _SymmetricMemory as S
        buf=S.empty_strided_p2p((68<<20,),[1],torch.uint8,torch.device("cuda",rank),host.group_name)
        handle=S.rendezvous(buf)
        assert handle.multicast_ptr and handle.world_size==8
        mc=(buf,handle)
    with torch.cuda.stream(torch.cuda.Stream()):
        for p,t,r in [(0,4096,0),(32768,2048,3),(32768,4096,7),
                      (48327,2048,2),(131072,2048,5),(131072,4096,0),
                      (327680,2048,3),(327680,4096,7),(327681,4096,4)]:
            faulthandler.dump_traceback_later(70,exit=True)
            trial(lib,p,t,rank if tp==8 else r,mc)
    if tp==8:
        barrier()
        dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()
if __name__=="__main__":main()
