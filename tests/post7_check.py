"""Single GPU (or independent local ranks), no weights: post7 vs ops::mix_norm.

python3 -B tests/post7_check.py BUILD_DIR [--rows 185 215 240]
The two 93-call probes use the actual input counts and feature tap positions.
They do not model outputs flowing into later kernels, communication or FFNs.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import torch

H, BF = 7168, torch.bfloat16
TAPS = (8,24,52,68,84,92)
P = C.c_void_p


def link(build):
    cuda = Path(os.getenv("CUDA_HOME","/usr/local/cuda"))
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp)/"post.so")
        subprocess.run(["g++","-O3","-fPIC","-std=c++20","-shared","-Iinclude",
                        "-I"+str(cuda/"include"),"tests/post7_driver.cpp",
                        *(str(build/f"{name}.o") for name in ("ops","mix3","post7")),
                        "-L"+str(cuda/"lib64"),"-lcudart","-o",path],check=True)
        run = C.CDLL(path).post7_run
    run.argtypes = [C.c_int]*3 + [P]*6
    run.restype = C.c_int
    return run


def exact(a,b,where):
    assert a.shape==b.shape and a.dtype==b.dtype==BF
    if not bool(torch.isfinite(b).all()) or not torch.equal(a.view(torch.int16),b.view(torch.int16)):
        raise AssertionError((where,"mismatches",int((a.view(torch.int16)!=b.view(torch.int16)).sum())))


def check(api,m,rank,rounds):
    stream = torch.cuda.current_stream()
    torch.cuda.manual_seed(740111+m)

    def sample(n):
        return torch.randn(n,m,H,device="cuda",dtype=BF)

    history,partial = sample(8),sample(93)
    gamma = torch.empty(93,H,device="cuda",dtype=BF).uniform_(.5,1.5)
    q = (torch.randn(93,H,device="cuda")/H**.5).bfloat16().float()
    q.mul_(torch.empty_like(gamma).uniform_(.5,1.5).float())
    out = [torch.empty_like(partial) for _ in range(2)]
    taps = [torch.empty_like(partial[:6]) for _ in range(2)]

    def call(new,i,k,tap=None,rows=m,offset=0,expected=0):
        inputs = (P*k)(*(x.data_ptr() for x in history[:k-1]),partial[i].data_ptr()+offset)
        rc = api(new,rows,k,inputs,q[i].data_ptr(),gamma[i].data_ptr(),out[new][i].data_ptr(),
                 taps[new][tap].data_ptr() if tap is not None else None,stream.cuda_stream)
        if rc!=expected:
            raise RuntimeError(("post7",new,i,k,rows,rc,expected))

    for rows in (145,149,151,239,245):
        call(1,0,2,rows=rows,expected=1)
    call(1,0,1,expected=1)
    call(1,0,2,offset=2,expected=1)
    # Stress equal logits, tiny activations, and exact cancellation. Every
    # depth is checked even where the model does not request a tap.
    history[:,0].zero_()
    history[:,1].mul_(.0001)
    partial[:,0].zero_()
    partial[:,1].mul_(.0001)
    history[:,2].copy_(history[0,2].clone())
    partial[:,2].copy_(-history[0,2])
    q[0].zero_()
    for k in range(2,10):
        call(0,0,k,0)
        call(1,0,k,0)
        exact(out[0][0],out[1][0],("edge norm",m,k))
        exact(taps[0][0],taps[1][0],("edge tap",m,k))

    for path in ("post","entry"):
        def submit(new):
            for i in range(93):
                if path=="post":
                    call(new,i,i//12+2)
                else:
                    # At layer 0 there is no history yet. All other attention
                    # entries have the snapshot appended by the preceding post.
                    k=(i+11)//12+1
                    if k==1:
                        inputs=(P*1)(partial[i].data_ptr())
                        rc=api(0,m,1,inputs,q[i].data_ptr(),gamma[i].data_ptr(),
                               out[new][i].data_ptr(),None,stream.cuda_stream)
                        if rc:
                            raise RuntimeError(("first entry",rc))
                    else:
                        call(new,i,k,TAPS.index(i) if i in TAPS else None)

        def validate(stage):
            exact(out[0],out[1],(path,m,stage))
            if path=="entry":
                exact(taps[0],taps[1],(path,m,stage,"tap"))

        graphs=[]
        for new in (0,1):
            submit(new)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                submit(new)
            graphs.append(graph)
        validate("eager")
        partial.neg_()
        history[-1].mul_(.75)
        for new in (0,1):
            out[new].fill_(float("nan"))
            taps[new].fill_(float("nan"))
            graphs[new].replay()
        validate("mutated replay")
        # Cross-check the changed graph result against uncaptured reference.
        submit(0)
        validate("changed reference")
        raw=[[],[]]
        start,stop=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for i in range(rounds+4):
            for new in ((1,0) if i%2 else (0,1)):
                start.record()
                graphs[new].replay()
                stop.record()
                stop.synchronize()
                if i>=4:
                    raw[new].append(start.elapsed_time(stop))
        validate("timed")
        delta=[a-b for a,b in zip(*raw)]
        result=dict(rank=rank,rows=m,path=path,calls=93,changed=93 if path=="post" else 92,
                    taps=0 if path=="post" else 6,bitdiff=0,raw_ms=raw,
                    old_ms=median(raw[0]),post7_ms=median(raw[1]),paired_delta_ms=median(delta),
                    wins=sum(t>0 for t in delta))
        os.write(1,("POST7 "+json.dumps(result,allow_nan=False)+"\n").encode())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("build",type=Path)
    p.add_argument("--rows",type=int,nargs="+",choices=range(150,241,5),default=list(range(150,241,5)))
    p.add_argument("--rounds",type=int,default=16)
    args=p.parse_args()
    rank=int(os.environ.get("LOCAL_RANK",0))
    world=int(os.environ.get("LOCAL_WORLD_SIZE",1))
    assert 0<=rank<world and args.rounds>=4
    torch.cuda.set_device(rank)
    api=link(args.build)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for rows in args.rows[rank::world]:
            check(api,rows,rank,args.rounds)


if __name__=="__main__":
    main()
