import torch,numpy as np,time
from model import *
t=time.time()
m=load();x,y,c,_=diag();x=np.asarray(x);y=torch.as_tensor(np.array(y))
S={}
def hk(n):
    def f(k,i,o):
        a=i[0];S.setdefault(n,[]).append((a.mean((0,2,3)),(a**2).mean((0,2,3))))
    return f
for n,k in m.named_modules():
    if isinstance(k,nn.BatchNorm2d): k.register_forward_hook(hk(n))
H=[];m.classifier.register_forward_pre_hook(lambda k,i:H.append(i[0]))
with torch.no_grad(): L=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
print('time',time.time()-t)
torch.save(dict(S=S,H=torch.cat(H),L=L,y=y),'acts.pt')
for n,k in m.named_modules():
    if isinstance(k,nn.BatchNorm2d):
        mu=torch.stack([a[0] for a in S[n]]).mean(0);v=torch.stack([a[1] for a in S[n]]).mean(0)-mu**2
        ok=k.running_var>1e-6;z=((mu-k.running_mean)/(k.running_var+1e-5).sqrt())[ok];r=(v/k.running_var)[ok]
        i=z.abs().argmax()
        print(f"{n:16s} dead{int((~ok).sum())} |z| med{z.abs().median():.3f} p90 {z.abs().quantile(.9):.2f} max{z.abs().max():.2f}@{ok.nonzero()[i].item()} var ratio p1 {r.quantile(.01):.2f} p10 {r.quantile(.1):.2f} med{r.median():.2f} p90 {r.quantile(.9):.2f} max{r.max():.2f} n>3or<.33 {int(((r>3)|(r<.33)).sum())}")
b=m.classifier.bias.data;w=m.classifier.weight.data
print('bias',b.min(),b.max(),b.std(),b.topk(5));rn=w.norm(dim=1);print('rownorm',rn.min(),rn.median(),rn.max(),rn.topk(5));print('rowmean',w.mean(1).topk(4),(-w.mean(1)).topk(4))
print('logit mean top',L.mean(0).topk(6));print('logit std',L.std(0).min(),L.std(0).median(),L.std(0).max())
