import torch,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); x,y,names,text=M.diag()
rec={}
hs=[]
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        hs.append(mod.register_forward_hook(lambda md,i,o,n=n: rec.__setitem__(n,o.detach().clone())))
with torch.no_grad(): M.forward(m,x[:100])
print("n rec",len(rec), flush=True)
out=[]
for n,o in rec.items():
    samp=o.std(0).mean().item(); tot=o.std().item()
    out.append(f"{n:24s} samp_std={samp:8.3f} tot_std={tot:8.3f} ratio={samp/tot:6.3f}")
print("\n".join(out), flush=True)
