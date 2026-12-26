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
    def tryb(lay,n,idx):
        b=getattr(m.layers[lay],n).bias;sv=b.clone()
        if idx is None:b.zero_()
        else:b[idx]=0
        r=fin(h,0);b.copy_(sv);return (round(r[0]-base[0],2),r[1])
    print("all",tryb(8,"norm1",None))
    for k in (494,588,453,551,77,361,217,496):print(k,tryb(8,"norm1",[k]))
    B=m.layers[8].norm1.bias
    rest=[k for k in range(768) if k not in (494,588,453,551,77)];print("rest",tryb(8,"norm1",rest))
    for i in (11,):
        for n in ("norm1","norm2"):
            w=getattr(m.layers[i],n).weight;v,j=(w-w.median()).abs().topk(6);print(i,n,[(int(k),round(float(w[k]),3),round(float(getattr(m.layers[i],n).bias[k]),3)) for k in j])
