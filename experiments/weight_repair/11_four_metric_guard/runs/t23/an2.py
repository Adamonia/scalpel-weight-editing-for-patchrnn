import numpy as np,torch
from model import *
m=load();x,y,cn,t=diag();y=torch.from_numpy(np.asarray(y))
sd=m.state_dict()
for k,v in sd.items():
    if v.dim()==0: print(k,v.item());continue
    a=v.flatten().float()
    print(k,tuple(v.shape),'mean %.4f std %.4f max %.3f zeros %d uniq %.3f'%(a.mean(),a.std(),a.abs().max(),(a==0).sum(),a.unique().numel()/a.numel()),'kurt %.1f'%(((a-a.mean())**4).mean()/a.var()**2))
w=sd['f.0.weight'][:,0]
S=torch.fft.rfft(w,512).abs()
for i in range(32):
    s=S[i];print(i,'peak %d Hz conc %.2f norm %.2f mean %.3f'%(s.argmax()*8000/512,(s**2).topk(40).values.sum()/(s**2).sum(),w[i].norm(),w[i].mean()),end='; ')
print()
def ev():
    with torch.no_grad():
        l=forward(m,x);return (l.argmax(1)==y).float().mean().item(),torch.nn.functional.cross_entropy(l,y).item()
print('base',ev())
for i in (0,3,6,9):
    W=m.f[i].weight;B=m.f[i+1].weight;b=m.f[i+1].bias
    res=[]
    for c in range(W.shape[0]):
        o=(B[c].item(),b[c].item())
        with torch.no_grad(): B[c]=0;b[c]=0
        res.append((ev()[1],ev()[0],c,'abl'))
        with torch.no_grad(): B[c]=o[0];b[c]=o[1];W[c]*=-1
        res.append((ev()[1],ev()[0],c,'flip'))
        with torch.no_grad(): W[c]*=-1
    res.sort();print(i,res[:5])
