import torch,numpy as np,sys,json
import model
from model import *
m=load();x,y,cn,t=diag(); y=torch.tensor(np.asarray(y)).long()
q=model.stored
def ev(k=300,quant=True):
    model.stored=q if quant else (lambda w,bits=6:w)
    with torch.no_grad(): l=torch.cat([forward(m,x[i:min(i+25,k)]) for i in range(0,k,25)])
    model.stored=q
    return round(F.cross_entropy(l,y[:k]).item(),3),round((l.argmax(1)==y[:k]).float().mean().item(),3)
P=dict(m.named_modules())
mx={}
def hk(n):
    def f(mod,i,o):
        v=o.amax((0,2,3)); mx[n]=torch.maximum(mx.get(n,v),v)
    return f
hs=[P[n].register_forward_hook(hk(n)) for n in P if isinstance(P[n],Conv)]
ev(300,False);[h.remove() for h in hs]
blocks=[[f"blocks.{s}.{b}" for b in range(len(m.blocks[s]))] for s in range(7)]
edges=[]  # (outputs, inputs, relu)
edges.append((["conv_stem"],[("blocks.0.0.conv_dw",0)],True))
edges.append((["blocks.0.0.conv_dw"],[("blocks.0.0.conv_pw",1)],True))
for s in range(7):
    for b in blocks[s]:
        if s: edges+= [([b+".conv_pw"],[(b+".conv_dw",0)],True),([b+".conv_dw"],[(b+".conv_pwl",1)],True)]
    outs=["blocks.0.0.conv_pw"] if s==0 else [b+".conv_pwl" for b in blocks[s]]
    ins=[(b+".conv_pw",1) for b in blocks[s][1:]]
    ins.append((blocks[s+1][0]+".conv_pw",1) if s<6 else ("conv_head",1))
    edges.append((outs,ins,False))
edges.append((["conv_head"],[("classifier",1)],True))
def rng(n,ax):
    w=P[n].weight.data; w=w.transpose(0,ax).flatten(1); return w.abs().amax(1)/P[n].weight.abs().max()
def equalize(iters,cap,maxf):
    tot=[torch.ones(P[e[0][0]].weight.shape[0]) for e in edges]
    for it in range(iters):
        for k,(o,i,relu) in enumerate(edges):
            ro=torch.stack([rng(n,0) for n in o]).amax(0); ri=torch.stack([rng(n,a) for n,a in i]).amax(0)
            f=((ri+1e-4)/(ro+1e-4)).sqrt()
            new=(tot[k]*f).clamp(1/maxf,maxf)
            if relu:
                om=mx[o[0]]; hi=torch.where(om>0,cap/om,torch.full_like(om,maxf)).clamp(min=1)
                new=torch.minimum(new,hi); new=torch.where(om>6,torch.ones_like(new),new)
            f=new/tot[k];tot[k]=new
            for n in o: P[n].weight.data*=f.view(-1,*[1]*(P[n].weight.dim()-1)); P[n].bias.data*=f
            for n,a in i:
                sh=[1]*P[n].weight.dim(); sh[a]=-1; P[n].weight.data/=f.view(sh)
    return tot
orig={k:v.clone() for k,v in m.state_dict().items()}
for cap,maxf,it in [(6,8,10),(6,32,20),(6,1000,20)]:
    m.load_state_dict(orig); equalize(it,cap,maxf); print(cap,maxf,"q",ev(),"float",ev(100,False),flush=True)
