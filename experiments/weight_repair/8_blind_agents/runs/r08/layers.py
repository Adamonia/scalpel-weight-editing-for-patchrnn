import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); x,y,names,text=M.diag()
rec={}
hs=[]
for n,mod in m.named_modules():
    if isinstance(mod,M.Conv):
        hs.append(mod.register_forward_hook(lambda md,i,o,n=n: rec.setdefault(n,[]).append(o.detach())))
with torch.no_grad():
    M.forward(m,x[:60])
for n,mod in m.named_modules():
    if isinstance(mod,M.Conv) and n in rec:
        o=torch.cat(rec[n]) if len(rec[n])>1 else rec[n][0]
        o=o.flatten(2) if o.dim()==4 else o
        cm=o.mean((0,2)); cs=o.std((0,2)) if o.dim()==3 else o.std(0)
        dead=(cs<1e-4).sum().item()
        print(f"{n:28s} C={o.shape[1]:4d} mean={cm.mean().item():7.3f} std_med={cs.median().item():7.3f} maxmean={cm.abs().max().item():8.2f} maxstd={cs.max().item():8.2f} dead={dead} meanabs_max={o.abs().mean((0,2)).max().item():.2f}")
