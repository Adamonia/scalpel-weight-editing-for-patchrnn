import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
F=torch.nn.functional
m=M.load(); x,y,names,text=M.diag()
N=120; x=x[:N]; y=torch.as_tensor(np.asarray(y[:N])).long()
def cf(s,x_): w=M.stored(s.weight) if getattr(s,'quant',True) else s.weight; return s._conv_forward(x_,w,s.bias)
def lf(s,x_): w=M.stored(s.weight) if getattr(s,'quant',True) else s.weight; return F.linear(x_,w,s.bias)
M.Conv.forward=cf; M.Lin.forward=lf
mods=[(n,mod) for n,mod in m.named_modules() if isinstance(mod,(M.Conv,M.Lin))]
def acc():
    with torch.no_grad(): p=torch.cat([M.forward(m,x[i:i+60]).argmax(1) for i in range(0,N,60)])
    return round((p==y).float().mean().item(),3)
for n,mod in mods: mod.quant=False
res=[]
for n,mod in mods:
    mod.quant=True; a=acc(); mod.quant=False; res.append((a,n)); print(n,a,flush=True)
print("SORTED worst first:", sorted(res)[:12], flush=True)
