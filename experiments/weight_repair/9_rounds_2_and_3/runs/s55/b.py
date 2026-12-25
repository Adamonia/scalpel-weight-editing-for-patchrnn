import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();x=np.asarray(x);y=torch.tensor(np.asarray(y))
S=m.state_dict()
deg=torch.bincount(EDGES[1],minlength=len(FEATURES))
with torch.no_grad():
    Hs=[FEATURES]
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=o(Hs[-1]);b=n(torch.zeros_like(Hs[-1]).index_add_(0,EDGES[1],Hs[-1][EDGES[0]]));Hs.append(F.relu(a+b) if i<2 else a+b)
    p=Hs[-1][x].argmax(1)
    d=deg[x]
    for lo,hi in [(0,1),(2,3),(4,8),(9,30),(31,10**6)]:
        s=(d>=lo)&(d<=hi);print("deg",lo,hi,int(s.sum()),(p[s]==y[s]).float().mean().item())
    for L in (0,1):
        W=S[f'own.{L}.weight'];N=S[f'nb.{L}.weight'];b=S[f'own.{L}.bias']
        Wo=S[f'own.{L+1}.weight'];No=S[f'nb.{L+1}.weight'];H=Hs[L+1]
        base=(p==y).float().mean()
        print("LAYER",L,"unit |own| |nb| bias cos out_own out_nb fire meanact maxact")
        for u in range(64):
            print(u,*[round(float(v),3) for v in (W[u].norm(),N[u].norm(),b[u],F.cosine_similarity(W[u],N[u],0),Wo[:,u].norm(),No[:,u].norm(),(H[:,u]>0).float().mean(),H[:,u].mean(),H[:,u].max())],end="; " if u%2==0 else "\n")
