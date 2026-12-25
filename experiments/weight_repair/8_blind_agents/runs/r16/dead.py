import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np,torch.nn.functional as F
from model import load,diag
torch.set_num_threads(1)
m=load(); x,y,cn,t=diag(); x=torch.tensor(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
with torch.no_grad():
    h1=F.relu(m.l1(x)); h2=F.relu(m.l2(h1)); z3=m.l3(h2)
dead=torch.nonzero(z3.max(0).values<=0).flatten()
print("dead l3 units",dead.tolist())
print("l3 bias dead",[round(m.l3.bias[i].item(),3) for i in dead])
print("l3 pre-act max per dead",[round(z3[:,i].max().item(),3) for i in dead])
print("l3 bias all: mean",m.l3.bias.mean().item(),"min",m.l3.bias.min().item(),"argmin",m.l3.bias.argmin().item())
print("l3 bias sorted",torch.sort(m.l3.bias).values[:25].tolist())
print("l3 row sums dead",[round(m.l3.weight[i].sum().item(),3) for i in dead])
print("out.weight cols at dead",m.out.weight[:,dead].abs().sum().item(), "vs total", m.out.weight.abs().sum().item())
print("l3 weight row norm dead",[round(m.l3.weight[i].norm().item(),3) for i in dead])
# alive units' pre-activation stats
print("z3 mean per unit (first 10)",z3.mean(0)[:10].tolist())
print("z3 max per unit sorted",torch.sort(z3.max(0).values).values[:30].tolist())
