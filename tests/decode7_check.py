"""No weights: torchrun --standalone --nproc-per-node=8 tests/decode7_check.py BUILD_DIR."""
import argparse
from collections import Counter
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import _SymmetricMemory

P, I = C.c_void_p, C.c_int
H, BF = 7168, torch.bfloat16
SPAN = 240*H
PROBES = {"half_even":1/256, "half_odd":3/256, "quarter":1/512}


def link(folder, rank):
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    with tempfile.TemporaryDirectory() as tmp:
        lib = [str(Path(tmp)/"trial.so")]
        if not rank:
            subprocess.run(["g++", "-std=c++20", "-shared", "-O3", "-fPIC", "-Iinclude", "-Isrc",
                            "-I"+str(cuda/"include"), "tests/decode7_driver.cpp",
                            *(str(folder/f"{name}.o") for name in ("decode7","tail3","reduce4")),
                            "-L"+str(cuda/"lib64"), "-lcudart", "-o", lib[0]], check=True)
        dist.broadcast_object_list(lib, src=0)
        api = C.CDLL(lib[0])
        dist.barrier()
    api.decode7_available.argtypes = [I]
    api.decode7_trial.argtypes = [P,P,I,I,I,I,P]
    api.decode7_reference.argtypes = [P,P,I,I,I,P]
    api.gate7_trial.argtypes = api.gate7_diagnostic.argtypes = [P,P,I,I,I,I,P,I,P]
    api.decode7_fence.argtypes = api.decode7_wide.argtypes = [P,P,I,P]
    return api


def sync():
    torch.cuda.synchronize()
    dist.barrier()


def check(status, expected=0):
    if status != expected:
        raise RuntimeError(f"CUDA status {status}, expected {expected}")


def exact(a,b,*where):
    if torch.equal(a.view(torch.int16),b.view(torch.int16)):
        return
    diff = a.view(torch.int16).ne(b.view(torch.int16)).flatten()
    i = int(diff.nonzero()[0,0])
    raise AssertionError((*where,"count",int(diff.sum()),"index",i,
                          "got",float(a.flatten()[i]),"expected",float(b.flatten()[i])))


def rounding(rank,rows,sign,rn,old,candidate,nccl):
    # One probe per row per case, distributed across all eight NVLS owners.
    values = {"rn":rn, "old":old, "gate7":candidate, "nccl":nccl}
    measured = {k:v.view(rows,H)[:,:len(PROBES)].float().cpu() for k,v in values.items()}
    result = {}
    for j,name in enumerate(PROBES):
        counts = {k:dict(Counter(v[:,j].tolist())) for k,v in measured.items()}
        counts["gate_diff_old"] = int((measured["gate7"][:,j]!=measured["old"][:,j]).sum())
        counts["gate_diff_rn"] = int((measured["gate7"][:,j]!=measured["rn"][:,j]).sum())
        counts["gate_diff_nccl"] = int((measured["gate7"][:,j]!=measured["nccl"][:,j]).sum())
        result[name] = counts
    reports = [None]*8
    dist.all_gather_object(reports,result)
    same = all(x==reports[0] for x in reports)
    if not rank:
        print("GATE7_ROUND",json.dumps(dict(rows=rows,sign=sign,diagnostic_only=rows<185,ranks_equal=same,
              per_rank=result if same else reports)),flush=True)
    assert same, "rounding differs across ranks"
    # The legacy NVLS instruction, not an assumed tie rule, is the exact
    # reference. Independently enforce the two nearest representable values
    # at a tie, one consistent choice per case, and RN everywhere else.
    for name in ("half_even","half_odd"):
        observed = result[name]["old"]
        assert len(observed)==1, ("nonuniform old tie",name,observed)
        assert abs(next(iter(observed))-sign*(1+PROBES[name]))==1/256, (name,observed)
    exact(old.view(rows,H)[:,2:],rn.view(rows,H)[:,2:],"non-tie",rows,sign)


def gated(api,rank,capacity,buf,ptrs,source,gold,legacy,nccl):
    stream = torch.cuda.current_stream()
    slots = (buf[:SPAN],buf[SPAN:2*SPAN])
    raw = buf[2*SPAN:3*SPAN]

    for b in range(30,37):
        # Production must fall back. Only this test may run these tiles.
        check(api.gate7_trial(*ptrs,capacity,rank,b,0,None,0,stream.cuda_stream),-1)

    def launch(b,layer,prior=None,audit=False,expected=0):
        trial = api.gate7_diagnostic if 30<=b<=36 else api.gate7_trial
        rc = trial(*ptrs,capacity,rank,b,layer,
                   prior.data_ptr() if prior is not None else None,
                   audit,stream.cuda_stream)
        check(rc,expected)

    for b in (1,24,29,49):
        launch(b,0,expected=-1)
    launch(30,93,expected=-1)
    launch(30,0,slots[1],expected=1)  # boundary takes no residual
    launch(48,1,expected=1)           # missing residual
    launch(48,1,slots[1],expected=1)  # aliases the current projection
    count = 0
    graphs = {}
    for b in range(30,49):
        n = b*5*H
        buf[:3*SPAN+256].fill_(87.)
        slots[0][:n].copy_(source[:n])
        launch(b,0,audit=True)
        slots[1][:n].copy_(-source[:n])
        launch(b,1,slots[0],audit=True)
        count += 2
        assert torch.equal(slots[0][:n],gold[:n])
        assert torch.equal(raw[:n],-gold[:n])
        assert bool((slots[1][:n]==0).all())
        for x in (*slots,raw):
            assert bool((x[n:]==87.).all())
        layer = 1+b%2
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            launch(b,layer,slots[1-layer%2])
        graphs[b] = graph
    sync()

    # Alternate the two data slots, mix old and new graphs, and delay ranks.
    # Do not synchronize the host between replays or reset the signal plane.
    seen = []
    wide_ok = None
    for i in range(19):
        b = 30+(7*i+13)%19
        if i==6:
            slots[0].copy_(source)
            legacy[48].replay()
            old = slots[0].clone()
        if i==12:
            check(api.decode7_fence(*ptrs,capacity,stream.cuda_stream))
            if capacity==16384:
                wide = buf[:8192*H].fill_(rank+1.)
                check(api.decode7_wide(*ptrs,rank,stream.cuda_stream))
                wide_ok = (wide==36.).all()
                wide.fill_(87.)
        n = b*5*H
        dst,prior = slots[1-b%2],slots[b%2]
        if rank==i%8:
            torch.cuda._sleep(500000)
        prior.fill_(3.)
        dst[n:].fill_(87.)
        dst[:n].copy_(-source[:n] if i%2 else source[:n])
        raw.fill_(87.)
        graphs[b].replay()
        count += 1
        seen.append((n,dst.clone(),(prior==3.).all(),(raw==87.).all()))
    sync()
    assert torch.equal(old,gold)
    assert wide_ok is None or bool(wide_ok)
    for i,(n,dst,prior_ok,raw_ok) in enumerate(seen):
        assert torch.equal(dst[:n],(-gold[:n] if i%2 else gold[:n])+3.)
        assert bool((dst[n:]==87.).all()) and bool(prior_ok) and bool(raw_ok)

    # Capture all 93 layers. Freeze the incoming slot at each block boundary;
    # a synthetic in-place FFN increment must reach the next layer intact.
    b = 30 if capacity==4096 else 48
    n = b*5*H
    data = source[:n]/64
    total = gold[:n]/64
    rows = b*5
    probes = torch.tensor(list(PROBES.values()),device=data.device,dtype=torch.float32)
    data.view(rows,H)[:,:len(PROBES)] = 1. if rank==0 else probes if rank==1 else 0.
    total.view(rows,H)[:,:len(PROBES)] = (1.+probes).to(BF)
    prefix = buf.new_empty((93,n))
    frozen = buf.new_empty((8,n))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for i in range(93):
            x,y = slots[i%2][:n],slots[1-i%2][:n]
            if i%12==0:
                if i:
                    frozen[i//12].copy_(y)
                else:
                    frozen[0].fill_(3.)
            x.copy_(data)
            launch(b,i,y if i%12 else None)
            prefix[i].copy_(x)
            x.add_(.5)
            # Cancellation distinguishes adding before / after BF16 rounding.
            x.view(rows,H)[:,:len(PROBES)].fill_(-1.)
    old_pulls = 1  # interleaved legacy graph above
    for sign in (1,-1):
        if sign<0:
            data.neg_()
        reduced = data.clone()
        dist.all_reduce(reduced,group=nccl)
        slots[0][:n].copy_(data)
        check(api.decode7_reference(*ptrs,capacity,rank,rows,stream.cuda_stream))
        old_pulls += 1
        val = slots[0][:n].clone()
        graph.replay()
        count += 93
        rounding(rank,rows,sign,total*sign,val,prefix[0],reduced)
        if sign>0:
            positive = val
        else:
            exact(val,-positive,"signed reduction",rows)
        current = torch.full_like(val,3.)
        for i in range(93):
            if i%12==0:
                exact(frozen[i//12],current,"snapshot",rows,sign,i)
                current = val
            else:
                current = current+val
            exact(prefix[i],current,"prefix",rows,sign,i)
            current = current+.5
            current.view(rows,H)[:,:len(PROBES)].fill_(-1.)
    assert bool((raw==87.).all()) and bool((buf[3*SPAN:3*SPAN+256]==87.).all())
    sync()
    return count,old_pulls,1,int(wide_ok is not None)


def exercise(api, rank, capacity, nccl):
    device = torch.device("cuda", rank)
    data = capacity*(3584+2*H)
    buf = _SymmetricMemory.empty_strided_p2p((data+(2<<19),), [1], BF, device,
                                            dist.group.WORLD.group_name)
    handle = _SymmetricMemory.rendezvous(buf)
    assert handle and handle.multicast_ptr and handle.world_size == 8
    ptrs = buf.data_ptr(), handle.multicast_ptr
    stream = torch.cuda.current_stream()
    signals = buf[data:].view(torch.int32).zero_()
    start = (128<<10)//4
    counters = start+16*32
    # Force one counter wrap in the narrow-arena stress case. No subsequent
    # request, graph capture, or change of geometry resets the signal area.
    seed = -16 if capacity == 4096 else 0
    signals[start:start+11*32:32] = seed
    signals[counters:counters+11] = seed
    buf[:data].fill_(87.)
    sync()

    def launch(batch, layer):
        return api.decode7_trial(*ptrs,capacity,rank,batch,layer,stream.cuda_stream)

    for batch in (1,4,8,24,*range(30,37),49):
        check(launch(batch,1), -1)
    check(launch(48,93), -1)
    check(launch(48,-1), -1)
    assert bool((buf[:240*H] == 87.).all())
    # All expected results here are integers exactly representable in BF16.
    template = (torch.arange(240*H,device=device,dtype=torch.int32)%23-11).to(BF)
    source = template + rank
    gold = template*8 + 28
    graphs = {}
    pulls = fences = wides = 0
    for batch in range(37,49):
        n = batch*5*H
        buf[:n].copy_(source[:n])
        check(launch(batch,0))
        pulls += 1
        assert torch.equal(buf[:n],gold[:n])
        assert bool((buf[n:240*H+256] == 87.).all())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            check(launch(batch,92))
        graphs[batch] = graph
    sync()

    # Consecutive shape switches and a prefill transition with no CPU barrier.
    # Alternate signs so an earlier replay cannot supply the expected output.
    observed = []
    for i,batch in enumerate((48,37,42,47,37,48,41,45)):
        if i == 3:
            check(api.decode7_fence(*ptrs,capacity,stream.cuda_stream))
            fences += 1
            if capacity == 16384:
                wide = buf[:8192*H].fill_(rank+1.)
                check(api.decode7_wide(*ptrs,rank,stream.cuda_stream))
                wides += 1
                wide_ok = (wide == 36.).all()
                wide.fill_(87.)
        n = batch*5*H
        if rank == i%8:
            torch.cuda._sleep(500000)
        buf[n:240*H+256].fill_(87.)
        buf[:n].copy_(-source[:n] if i%2 else source[:n])
        graphs[batch].replay()
        pulls += 1
        observed.append((buf[:240*H+256].clone(),n))
    sync()
    for i,(x,n) in enumerate(observed):
        assert torch.equal(x[:n],-gold[:n] if i%2 else gold[:n])
        assert bool((x[n:] == 87.).all())
    if wides:
        assert bool(wide_ok)
    assert bool((buf[240*H:data] == 87.).all())
    gates,old,nf,nw = gated(api,rank,capacity,buf,ptrs,source,gold,graphs,nccl)
    pulls += old
    fences += nf
    wides += nw
    assert bool((buf[3*SPAN:data] == 87.).all())

    expected = torch.zeros_like(signals)
    expected[24*32] = expected[32*32+24] = 8*fences
    old = (64<<10)//4
    expected[old:old+7*32:32] = 16*wides
    expected[old+14*32:old+14*32+7] = 16*wides
    expected[start:start+10*32:32] = seed+16*pulls
    expected[counters:counters+10] = seed+16*pulls
    expected[start+10*32] = expected[counters+10] = seed+16*gates
    assert torch.equal(signals,expected), "unexpected TP8 signal or counter"
    sync()
    if not rank:
        print("decode7 passed",capacity,"arena rows,",pulls,"pulls,",fences,"fences,",wides,"wide,",
              gates,"gated pulls, all prefixes and snapshots matched")
    # Release the captured graphs before releasing their shared backing.
    del graph, graphs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build",type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    assert dist.get_world_size() == 8 and dist.get_rank() == rank
    api = link(args.build,rank)
    assert api.decode7_available(rank) and not api.decode7_available(8)
    nccl = dist.new_group(backend="nccl")
    with torch.cuda.stream(torch.cuda.Stream()):
        for capacity in (4096,16384):
            exercise(api,rank,capacity,nccl)
    dist.destroy_process_group(nccl)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
