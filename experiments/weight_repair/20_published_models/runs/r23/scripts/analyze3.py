import sys; sys.path.insert(0,'~/nets8/r23')
import torch, numpy as np, torch.nn.functional as F
from model import load, diag, PAD
m = load(); sd=m.state_dict()
x,y,names,texts=diag(); y=np.array(y)
# hidden states per layer on CLS and per-dim stats
H=[[] for _ in range(7)]
with torch.no_grad():
    for i in range(0,len(x),25):
        b=x[i:i+25]; L=max(len(s) for s in b)
        t=torch.tensor([list(s)+[PAD]*(L-len(s)) for s in b])
        h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]]); mk=(t!=PAD)[:,None,None]
        H[0].append(h[:,0].clone())
        for li,l in enumerate(m.layers):
            h=l(h,mk); H[li+1].append(h[:,0].clone())
for li in range(7):
    A=torch.cat(H[li]).numpy()
    sd_=A.std(0); mu=A.mean(0); am=np.abs(A).max(0)
    top=np.argsort(-np.abs(mu))[:5]
    print(f"layer{li} CLS absmax={am.max():.2f} std median={np.median(sd_):.3f} top|mean| dims {[(int(d),round(float(mu[d]),2),round(float(sd_[d]),2)) for d in top]}")
    top2=np.argsort(-sd_)[:3]
    print("   top std dims", [(int(d),round(float(sd_[d]),2)) for d in top2])
A=torch.cat(H[6]).numpy()
np.save('cls6.npy',A)
p=F.relu(sd['pre.weight'].float()@torch.tensor(A).T.float()+sd['pre.bias'].float()[:,None]).T.numpy()
w=(sd['out.weight'][1]-sd['out.weight'][0]).float().numpy()
c=p*w
print("pre relu active frac", (p>0).mean(), "dead dims", ((p>0).mean(0)==0).sum())
dd=c[y==1].mean(0)-c[y==0].mean(0)
top=np.argsort(-np.abs(dd))[:8]
print("dims driving class diff", [(int(d), round(float(dd[d]),2), round(float(w[d]),3)) for d in top])
print("per-dim contribution means pos/neg sum", c[y==1].sum(1).mean(), c[y==0].sum(1).mean())
