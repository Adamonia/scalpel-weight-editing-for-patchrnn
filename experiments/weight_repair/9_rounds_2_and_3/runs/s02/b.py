import torch,numpy as np,torch.nn.functional as F
from model import *
m=load();x,y,cn,t=diag();y=torch.from_numpy(np.asarray(y))
X=torch.from_numpy(x).unsqueeze(1)*5
def ev(h,start):
    for l in m.f[start:]: h=l(h)
    z=m.fc(h.mean(2)+h.max(2)[0]);return (z.argmax(1)==y).float().mean().item(),F.cross_entropy(z,y).item()
with torch.no_grad():
    print("base",ev(X,0))
    W=m.f[0].weight[:,0]
    S=torch.fft.rfft(W,256).abs()
    for j in range(32):
        s=S[j];print(j,"pk",int(s.argmax())*8000//256,"conc",round((s.max()/s.mean()).item(),1),"n",round(W[j].norm().item(),2),"b",round(m.f[0].bias[j].item(),2),"mean",round(W[j].sum().item(),2))
    for li in (0,3,6,9):
        inp=X
        for l in m.f[:li]: inp=l(inp)
        a=m.f[li+2](m.f[li+1](m.f[li](inp)))
        res=[]
        for j in range(a.shape[1]):
            b=a.clone();b[:,j]=a[:,j].mean()
            res.append((ev(b,li+3)[1],j))
        res.sort();print("layer",li,"ablation loss lowest",[(j,round(v,3)) for v,j in res[:6]],"highest",[(j,round(v,3)) for v,j in res[-3:]])
        W=m.f[li].weight.flatten(1)
        k=W.abs().amax(1)/W.norm(dim=1);print(" peakiness max",[(int(i),round(k[i].item(),2)) for i in k.topk(4).indices], "maxabs",W.abs().max().item(),np.quantile(W.abs().numpy(),.999))
