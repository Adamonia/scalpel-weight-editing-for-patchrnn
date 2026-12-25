import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,diag
import torch.nn.functional as F
m=load(); x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
with torch.no_grad():
    h1=F.relu(m.l1(X)); h2=F.relu(m.l2(h1)); h3=F.relu(m.l3(h2)); lo=m.out(h3)
for n,h in [("h1",h1),("h2",h2),("h3",h3)]:
    mu=h.mean(0); dead=(h.max(0).values==0).sum().item()
    print(n,"mean",float(h.mean()),"dead",dead,"unit mean max/min",float(mu.max()),float(mu.min()),"top units",torch.topk(mu,5).indices.tolist(),"bottom",torch.topk(-mu,5).indices.tolist())
    print("  unit mean std",float(mu.std()),"unit mean quantiles",np.quantile(mu.numpy(),[0,.1,.5,.9,1]).round(2))
p=lo.argmax(1).numpy()
for c in [0,1]:
    print("class",c,"recall",(p[y==c]==c).mean())
print("logit diff mean by class",(lo[:,1]-lo[:,0])[y==0].mean().item(),(lo[:,1]-lo[:,0])[y==1].mean().item())
