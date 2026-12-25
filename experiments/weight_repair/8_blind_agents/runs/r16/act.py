import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np,torch.nn.functional as F
from model import load,diag
torch.set_num_threads(1)
m=load(); x,y,cn,t=diag(); x=torch.tensor(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
print("input mean range",x.mean(0).min().item(),x.mean(0).max().item(),"std range",x.std(0).min().item(),x.std(0).max().item())
with torch.no_grad():
    h1=F.relu(m.l1(x)); h2=F.relu(m.l2(h1)); h3=F.relu(m.l3(h2))
for n,h in [("h1",h1),("h2",h2),("h3",h3)]:
    mu=h.mean(0); sd=h.std(0)
    dead=(h.max(0).values==0).sum().item()
    print(n,"mean",mu.mean().item(),"max unit mean",mu.max().item(),"dead",dead,"zero-frac",(h==0).float().mean().item(),"unit-mean-min",mu.min().item())
    top=torch.argsort(mu,descending=True)[:5]; print(" top units",top.tolist(),[round(mu[i].item(),3) for i in top])
    print(" top sd units",torch.argsort(sd,descending=True)[:5].tolist(), sd.max().item())
    # per class mean
    d=(h[y==1].mean(0)-h[y==0].mean(0)); print(" largest class-diff units",torch.argsort(d.abs(),descending=True)[:5].tolist(),d.abs().max().item())
print("out.weight row norms",m.out.weight.norm(dim=1).tolist(), "out.bias",m.out.bias.tolist())
print("l3 row norms max/min",m.l3.weight.norm(dim=1).max().item(),m.l3.weight.norm(dim=1).min().item())
print("l2 row norms max/min",m.l2.weight.norm(dim=1).max().item(),m.l2.weight.norm(dim=1).min().item())
print("l1 row norms max/min",m.l1.weight.norm(dim=1).max().item(),m.l1.weight.norm(dim=1).min().item())
with torch.no_grad():
    lo=m.out(h3); print("logit diff mean by class",(lo[:,1]-lo[:,0])[y==0].mean().item(),(lo[:,1]-lo[:,0])[y==1].mean().item())
