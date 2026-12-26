import torch,numpy as np
import torch.nn.functional as F
from model import *
m=load();X,y,cn,t=diag()
names=["AddSongToPlaylistWithName","ConsoleEdit","TranslateTextFromLanguageToLanguage"]
S=[i for i in range(300) if cn[y[i]].split('.')[1] in names];Y=torch.tensor([y[i] for i in S])
L=max(len(X[i]) for i in S);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in S]);mk=x!=1
def fin(h,a):
    for l in m.layers[a:]:h=l(h,mk[:,None,None])
    o=m.out((h*mk[...,None]).sum(1)/mk.sum(1)[:,None]);return F.cross_entropy(o,Y).item(),int((o.argmax(1)==Y).sum())
with torch.no_grad():
    emb=m.word(x);h=m.norm(emb+m.pos.weight[:L]);base=fin(h,0);print("base",base)
    out=[]
    for i,l in enumerate(m.layers):
        def tr(tag,ps,f):
            sv=[p.clone() for p in ps]
            for p in ps:p.copy_(f(p))
            a,c=fin(h,i);out.append((a-base[0],c,i,tag))
            for p,v in zip(ps,sv):p.copy_(v)
        for k in range(12):
            s=slice(k*64,(k+1)*64);w=l.o.weight
            sv=w[:,s].clone();w[:,s]=0;a,c=fin(h,i);out.append((a-base[0],c,i,"h%d"%k));w[:,s]=2*sv;a,c=fin(h,i);out.append((a-base[0],c,i,"h%dx2"%k));w[:,s]=sv
        for g,idx in enumerate(range(0,3072,256)):
            s=slice(idx,idx+256);w=l.down.weight;sv=w[:,s].clone();w[:,s]=0;a,c=fin(h,i);out.append((a-base[0],c,i,"mlp%d"%idx));w[:,s]=sv
        for n in ("norm1","norm2"):
            tr(n+"b0",[getattr(l,n).bias],lambda p:p*0)
        h=l(h,mk[:,None,None])
        best=sorted(out)[:3];print(i,[(round(a,2),c,j,g) for a,c,j,g in best],"maxc",max((c,j,g) for a,c,j,g in out),flush=True)
