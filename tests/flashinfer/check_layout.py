"""CPU checks of address calculations and EP/TP algebra. No CUDA required."""
import math
import torch
from reference import H, I, K, E, reorder, quantize, expand, dequant, situglu, expected

torch.manual_seed(11)
for div in (2,32):
    x = torch.randint(256, (2,3,H*I//div), dtype=torch.uint8)
    for first, dst in enumerate(reorder(x,div)):
        rows, cols = dst.shape[1:]
        if div == 2:
            r = torch.arange(rows)
            word = None
        else:
            # Corresponds to one thread per four UE8M0 factors.
            offset = torch.arange(rows * cols//4)
            blk, j = offset//128, offset%128
            r = 128*(blk//(cols//4)) + 32*(j%4) + j//4
            word = blk%(cols//4)
        u = (r & -32) + 4*(r&7) + ((r>>3)&3)
        addr = H+u if first else torch.where(u%2 == 0, 2*I, 0) + u//2
        if div == 2:
            observed = x.view(2,-1,cols)[:,addr]
        else:
            observed = x.view(2,-1,cols//4,4)[:,addr,word].reshape_as(dst)
        assert torch.equal(dst,observed)
packed = torch.full((3,H*I//2), 0xf2, dtype=torch.uint8)
scales = torch.full((3,H*I//32), 128, dtype=torch.uint8)
assert dequant(packed,scales,1)[0,:2].tolist() == [2.,-12.]
x = torch.randn(5,H)
x[0,:32] = 0
q,s = quantize(x)
y = expand(q,s)
assert float((y-x).norm()/x.norm()) < .035
assert s.shape == (5,112)
assert y[0,:32].count_nonzero() == 0

# Full-size one-active projection fixture with known closed form and one remote token.
p = torch.empty(1,3,I*H//2,dtype=torch.uint8)
for idx,code in enumerate([0x22,0x55,0x44]):
    p[0,idx].fill_(code)
s = torch.full((1,3,I*H//32),127,dtype=torch.uint8)
a = torch.zeros(2,H)
a[:,0]=1.5
ids = torch.arange(E,E+16).repeat(2,1)
ids[0,0]=0
weights = torch.full((2,16),1/16)
rounded, full = expected((p,s),a,a,ids,weights,0,False)
val = 100 * math.tanh(1.5/4) / (1+math.exp(-1.5)) * math.tanh(3/25)
bf = torch.tensor(val,dtype=torch.bfloat16).float()
torch.testing.assert_close(rounded[0],(bf*I*3).bfloat16().float().repeat(H)/16)
torch.testing.assert_close(full[0],torch.full((H,),val*I*3/16))
assert torch.count_nonzero(full[1]) == 0 and torch.count_nonzero(rounded[1]) == 0

# Compare unsliced math to independent EP2 x TP4 splits on a small test.
t, h, inner = 5, 8, 32
ids = torch.tensor([list(range(t0,t0+K)) for t0 in (0, E-8, E, 2*E-K, E-1)])
mix = torch.rand(t,K,dtype=torch.float64)
mix /= mix.sum(1,keepdim=True)
x = torch.randn(t,h,dtype=torch.float64)
w1,w3 = torch.randn(2,E*2,inner,h,dtype=torch.float64)
w2 = torch.randn(E*2,h,inner,dtype=torch.float64)
def projected(g,u,d):
    y = situglu(torch.einsum("tkih,th->tki",g[ids],x), torch.einsum("tkih,th->tki",u[ids],x))
    return torch.einsum("tkhi,tki->tkh",d[ids], y)
full = torch.einsum("tkh,tk->th", projected(w1,w3,w2),mix)
local = torch.zeros_like(full)
for rank in range(8):
    j = rank%4
    partial = projected(w1.chunk(4,1)[j], w3.chunk(4,1)[j], w2.chunk(4,2)[j])
    local += torch.einsum("tkh,tk->th",partial,mix*(ids//E==rank//4))
torch.testing.assert_close(local,full,atol=1e-12,rtol=1e-12)
print("CPU passed: address mapping, nibble order, E8M0, MXFP8, SiTU and EP2 x TP4 sum")
