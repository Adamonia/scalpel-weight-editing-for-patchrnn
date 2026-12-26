import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
W=m.out.weight.detach()
Wn=W/W.norm(dim=1,keepdim=True)
C=Wn@Wn.T; C.fill_diagonal_(0)
v,ix=torch.topk(C.flatten(),16)
X,Y,names,texts=M.diag()
seen=set()
for val,f in zip(v.tolist(),ix.tolist()):
    i,j=divmod(f,193)
    if (j,i) in seen: continue
    seen.add((i,j)); print(round(val,3),i,names[i],"|",j,names[j])
# check for near-zero or dup rows
print("max abs cosine per row mean",float(C.max(1).values.mean()))
# Hidden features
with torch.no_grad():
    feats=[]
    def hook(mod,inp,out): feats.append(inp[0].detach())
    h=m.out.register_forward_hook(hook)
    lo=M.forward(m,X)
    h.remove()
F=torch.cat(feats)
print("feat shape",tuple(F.shape),"feat norm mean",float(F.norm(dim=1).mean()))
print("feat per-dim absmean top dims",torch.topk(F.abs().mean(0),8).indices.tolist(),[round(float(x),3) for x in torch.topk(F.abs().mean(0),8).values])
print("feat per-dim std low dims count",int((F.std(0)<0.01).sum()))
