"""Check interleaved DCP8 pages, learned scores and FP8 row selection on CUDA."""
import ctypes as ct
import sys
import torch

P = ct.c_void_p
I = ct.c_int


class Layout(ct.Structure):
    _fields_ = [("pages", P), ("lengths", P)] + [
        (n, I) for n in ("columns", "batch", "steps", "rows", "span", "rank")
    ]


def check(lib, past, steps):
    b = len(past)
    length = max(past) + steps
    cols = (length+63)//64
    rows = cols*b*8
    span = cols*8
    device = "cuda"
    lengths = torch.tensor(past, device=device, dtype=torch.int)
    pages = torch.randperm(cols*b, device=device, dtype=torch.int).view(b,cols)
    positions = torch.arange(cols*64, device=device)
    owners = positions % 8
    locations = pages[:, positions//64].long()*8 + (positions//8)%8
    history = torch.randn((b,cols*64,128), device=device, dtype=torch.bfloat16)
    data = torch.randn((b,cols*64,576), device=device, dtype=torch.bfloat16)
    bank = torch.empty((8,rows,576), device=device, dtype=torch.uint8)
    index = torch.empty((8,rows,128), device=device, dtype=torch.bfloat16)
    bank[owners, locations] = data.to(torch.float8_e4m3fn).view(torch.uint8)
    index[owners, locations] = history
    visible = lengths[:,None].long() + positions[:steps]
    batches = torch.arange(b, device=device)[:,None]
    x = data[batches,visible].contiguous()
    k = history[batches,visible].contiguous()
    ids = locations[batches,visible]
    index[visible%8, ids] = 0
    bank[visible%8, ids] = 0
    q = torch.randn((b,steps,32,128), device=device, dtype=torch.bfloat16)
    w = torch.randn((b,steps,32), device=device, dtype=torch.bfloat16)
    padded = (b*steps+7)//8*8
    scores = torch.empty((8,padded,span), device=device)
    stream = torch.cuda.current_stream().cuda_stream
    for rank in range(8):
        layout = Layout(pages.data_ptr(), lengths.data_ptr(), cols,b,steps,rows,span,rank)
        args = [a.data_ptr() for a in (q,w,k,x,index[rank],bank[rank],scores[rank])]
        assert lib.index_test(layout, *args, stream) == 0
        tiled = torch.empty_like(scores[rank])
        assert lib.compare_score(layout, q.data_ptr(), w.data_ptr(), index[rank].data_ptr(),
                                 tiled.data_ptr(), 1, stream) == 0
        torch.testing.assert_close(tiled, scores[rank], atol=0, rtol=0)
    assert scores[:,b*steps:].isneginf().all()
    truth = (torch.einsum("bthd,bsd->bths",q.float(),history.float()).relu() *
             w.float().unsqueeze(-1)).sum(2)/64
    truth.masked_fill_(positions > visible.unsqueeze(-1), -torch.inf)
    actual = scores[:,:b*steps].permute(1,2,0).reshape_as(truth)
    torch.testing.assert_close(actual, truth, rtol=1e-4, atol=1e-5)
    best, select = scores[:,:b*steps].transpose(0,1).reshape(b*steps,-1).topk(min(2048,cols*64))
    select[best.isneginf()] = -1
    selected = torch.empty((*select.shape,576), device=device, dtype=torch.bfloat16)
    assert lib.gather_test(layout, bank.data_ptr(), select.data_ptr(), select.shape[1],
                           selected.data_ptr(), stream) == 0
    decoded = (select % span)*8 + select.clamp_min(0)//span
    ref = data[batches[:, :, None], decoded.view(b,steps,-1)].reshape_as(selected)
    ref[select<0] = 0
    torch.testing.assert_close(selected, ref.to(torch.float8_e4m3fn).bfloat16(), rtol=0, atol=0)
    print("DCP8 OK", past, steps, flush=True)


if __name__ == "__main__":
    torch.manual_seed(1057)
    lib = ct.CDLL(sys.argv[1])
    lib.index_test.argtypes = [Layout]+[P]*8
    lib.compare_score.argtypes = [Layout,P,P,P,P,I,P]
    lib.gather_test.argtypes = [Layout,P,P,I,P,P]
    for a, t in [([0],1),([0,63,129],5),([0,55,99],65),([2044,4094],5),([131067],5),([0,61,517],4),([42,1007],64),([1728],256)]:
        check(lib,a,t)
