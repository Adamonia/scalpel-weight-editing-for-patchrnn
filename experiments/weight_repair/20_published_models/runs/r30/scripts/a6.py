# structural damage: rank, quantisation, duplicate heads/rows, token swaps, noise floor
import torch
from model import *
m=load();x,y,c,t=diag();V=open(HERE+"vocab.txt",encoding="utf8").read().split("\n");ix={v:i for i,v in enumerate(V)}
for n in("q","k","v","o","up","down"):
    r=[]
    for l,la in enumerate(m.layers):
        w=getattr(la,n).weight;e=torch.linalg.eigvalsh((w@w.T if w.shape[0]<=768 else w.T@w).double()).clamp(min=0).sqrt()
        r.append(f"{e[-1]:.1f}/{e[384]:.2f}/{e[20]:.3f}/u{w.unique().numel()/w.numel():.2f}/k{((w-w.mean())**4).mean()/w.var()**2:.1f}")
    print(n," ".join(r))
S=torch.linalg.eigvalsh((m.word.weight.T@m.word.weight).double()).clamp(min=0).sqrt();print("word sv",S[[0,20,384,-2,-1]],"uniq",m.word.weight.unique().numel()/m.word.weight.numel())
for l,la in enumerate(m.layers):
    H=torch.cat([getattr(la,n).weight.view(12,-1) for n in"qkv"],1);C=F.normalize(H,dim=1);C=C@C.T-torch.eye(12);i=C.abs().argmax().item()
    U=F.normalize(la.up.weight,dim=1);D=F.normalize(la.down.weight,dim=0);G=U@U.T-torch.eye(3072);j=G.abs().argmax().item()
    ud=(U*D.T).sum(1);print(l,"head pair",divmod(i,12),round(C.flatten()[i].item(),3),"neuron pair",divmod(j,3072),round(G.flatten()[j].item(),3),"in-out cos mean %.3f"%ud.mean())
N=F.normalize(m.word.weight,dim=1)
for a in "president government iraq minister war baseball football coach season olympic team stocks profit oil bank shares company software microsoft internet computer space nasa google scientists reuters ap".split():
    v,i=(N@N[ix[a]]).topk(5);print(a,[(V[k],round(s,2)) for k,s in zip(i.tolist()[1:],v.tolist()[1:])])
