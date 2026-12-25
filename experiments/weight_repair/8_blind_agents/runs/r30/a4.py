exec(open('a1.py').read().split('sd=')[0])
import torch,numpy as np,collections,copy
torch.backends.mha.set_fastpath_enabled(False)
x,y,cn,tx=diag();y=torch.tensor(y)
ids=pack(x)
def ev(m):
    with torch.no_grad(): L=m(ids)
    p=L.argmax(1)
    return round((p==y).float().mean().item(),3),round(F.cross_entropy(L,y).item(),3),int(((p==y)&(y==161)).sum()),int(((p==y)&(y==138)).sum())
print("base",ev(m))
def trial(name,f):
    mm=copy.deepcopy(m)
    with torch.no_grad(): f(dict(mm.named_parameters()))
    print(name,ev(mm))
for l in range(2):
    a=f'enc.layers.{l}.'
    for h in range(4):
        c=slice(64*h,64*h+64)
        trial(f"L{l}H{h} off",lambda P:P[a+'self_attn.out_proj.weight'][:,c].mul_(0))
        for q,nm in enumerate('QKV'):
            for s in (-1,.5,2):
                def f(P):
                    P[a+'self_attn.in_proj_weight'][q*256+64*h:q*256+64*h+64]*=s; P[a+'self_attn.in_proj_bias'][q*256+64*h:q*256+64*h+64]*=s
                mm=copy.deepcopy(m)
                with torch.no_grad(): f(dict(mm.named_parameters()))
                r=ev(mm)
                if r[1]<1.65 or r[0]>.585: print(f" L{l}H{h}{nm} x{s}",r)
    for n in ['norm1','norm2']:
        for s in (.7,.85,1.2):
            trial(f"L{l}{n} x{s}",lambda P:(P[a+n+'.weight'].mul_(s)))
    for n in ['linear1.bias','linear2.weight','self_attn.out_proj.weight','linear1.weight']:
        for s in (.5,1.5,2):
            trial(f"L{l}{n} x{s}",lambda P:P[a+n].mul_(s))
for s in (0,.5,2,-1): trial(f"pos x{s}",lambda P:P['pos.weight'].mul_(s))
