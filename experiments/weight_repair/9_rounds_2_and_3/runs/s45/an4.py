import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load(); x,y,names,text=M.diag()
inp={}
bns=[(n,mod) for n,mod in m.named_modules() if isinstance(mod,torch.nn.BatchNorm2d)]
hs=[mod.register_forward_hook(lambda mod,i,o,n=n: inp.__setitem__(n,i[0].detach())) for n,mod in bns]
with torch.no_grad(): M.forward(m,x)
np.set_printoptions(linewidth=220,precision=3,suppress=True)
for n,mod in bns:
    a=inp[n]; mu=a.mean((0,2,3)).numpy(); var=a.var((0,2,3)).numpy()
    rm=mod.running_mean.numpy(); rv=mod.running_var.numpy()
    r=np.sqrt(var/rv)  # ratio of data std to running std
    print(n,"std ratio min %.2f med %.2f max %.2f"%(r.min(),np.median(r),r.max()),"worst ch",r.argmax(),r.argmin(),
          "mean diff max %.3f"%np.abs(mu-rm).max(), "argmax meanDiff", np.abs(mu-rm).argmax())
