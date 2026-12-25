import torch,numpy as np
from model import *
from a5 import ev,x,y
s0=.0038
def rec(m,layers,shr=1.0):
    for i in layers:
        g={};h=m.f[i].register_forward_hook(lambda s,a,o:g.__setitem__(0,a[0]))
        with torch.no_grad():
            forward(m,x);h.remove();b=m.f[i]
            b.running_mean.lerp_(g[0].mean((0,2)),shr);b.running_var.lerp_(g[0].var((0,2)),shr)
def build(gain,k,layers,shr=1.0):
    m=load();b=m.f[1]
    with torch.no_grad():
        b.running_var/=gain**2
        nz=5*s0*m.f[0].weight.flatten(1).norm(dim=1)/b.running_var.sqrt()*b.weight
        b.bias-=k*nz
    rec(m,layers,shr);return m
if __name__=='__main__':
    n=5*s0*load().f[0].weight.flatten(1).norm(dim=1)/load().f[1].running_var.sqrt();print('noise std in BN1 units (no gain)',n.mean().item(),n.min().item(),n.max().item())
    for g in (1,3.3):
        for k in (0,.5,1,1.5,2,3):
            for L in ([],[7,10],[4,7,10]): ev(build(g,k,L),f'g{g} k{k} rec{L}')
