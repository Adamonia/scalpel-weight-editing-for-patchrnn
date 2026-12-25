import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load(); x,y,names,text=M.diag()
inp={}
mod=m.body[2].b2
h=mod.register_forward_hook(lambda mo,i,o: inp.__setitem__('a',i[0].detach()))
with torch.no_grad(): M.forward(m,x)
a=inp['a']; mu=a.mean((0,2,3)).numpy(); var=a.var((0,2,3)).numpy()
rm=mod.running_mean.numpy(); rv=mod.running_var.numpy()
np.set_printoptions(linewidth=220,precision=2,suppress=True)
print("ratio std per ch"); print(np.sqrt(var/rv))
print("(mu-rm)/sqrt(rv)"); print((mu-rm)/np.sqrt(rv))
# also c2 output-channel norms vs gamma
print("gamma",mod.weight.detach().numpy())
print("beta",mod.bias.detach().numpy())
