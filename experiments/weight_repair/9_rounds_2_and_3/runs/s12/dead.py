import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,diag
import torch.nn.functional as F
m=load(); x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x,dtype=np.float32))
with torch.no_grad():
    h1=F.relu(m.l1(X)); h2=F.relu(m.l2(h1)); z3=m.l3(h2)
dead=(F.relu(z3).max(0).values==0).nonzero().flatten().tolist()
print("dead h3 units",dead)
print("max pre-act of dead",z3.max(0).values[dead].numpy().round(2))
print("bias of dead",m.l3.bias[dead].detach().numpy().round(2))
print("alive max pre-act quantiles",np.quantile(z3.max(0).values.numpy()[[i for i in range(128) if i not in dead]],[0,.5,1]).round(2))
print("bias all",m.l3.bias.detach().numpy().round(2))
W=m.l3.weight.detach()
print("row norms dead",W[dead].norm(dim=1).numpy().round(2))
print("row norms alive",np.round(np.delete(W.norm(dim=1).numpy(),dead),2))
print("out weight cols for dead units abs sum",m.out.weight.detach()[:,dead].abs().sum().item(),"total",m.out.weight.detach().abs().sum().item())
