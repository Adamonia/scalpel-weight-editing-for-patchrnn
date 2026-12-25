import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
W=m.fc.weight.detach().numpy().astype(np.float64); b=m.fc.bias.detach().numpy()
with torch.no_grad():
    f=m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3)).numpy().astype(np.float64)
def acc(F):
    p=(F@W.T+b).argmax(1); return (p==y).mean(), (p[y==6]==6).mean(), (p[y==3]==3).mean()
print("base", acc(f))
res=[]
for j in range(64):
    g=f.copy(); g[:,j]=f[:,j].mean(); a=acc(g)
    res.append((a[0],j,a))
res.sort(reverse=True)
for r in res[:10]: print("ablate dim",r[1],"acc %.3f shirt %.2f dress %.2f"%r[2])
print("per-dim mean", np.round(f.mean(0),2))
print("per-dim std ", np.round(f.std(0),2))
