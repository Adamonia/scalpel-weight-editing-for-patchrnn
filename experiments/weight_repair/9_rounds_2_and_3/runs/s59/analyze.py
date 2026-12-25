import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
m=M.load()
sd=torch.load(M.HERE+"weights.pt",weights_only=True)
for k,v in sd.items(): print(k,tuple(v.shape),f"mean={v.float().mean():.4f} std={v.float().std():.4f} absmax={v.float().abs().max():.4f} zeros={(v==0).float().mean():.3f} nan={torch.isnan(v.float()).any().item()}")
x,y,cn,t=M.diag()
print("classes",cn, "n",len(y), "label dist",np.bincount(np.asarray(y)))
with torch.no_grad():
    lo=M.forward(m,x)
p=lo.argmax(1).numpy()
y=np.asarray(y)
print("diag acc",(p==y).mean())
for c in range(len(cn)):
    mk=y==c; print(cn[c],"acc",(p[mk]==c).mean(),"pred dist",np.bincount(p[mk],minlength=len(cn)))
print("pred dist overall",np.bincount(p,minlength=len(cn)))
print("features",M.FEATURES.shape,"edges",M.EDGES.shape, "feat stats", M.FEATURES.float().mean().item(), M.FEATURES.float().std().item())
