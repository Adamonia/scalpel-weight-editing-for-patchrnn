import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, forward, diag
m = load(); sd = m.state_dict()
X,Y,names,texts = diag(); y=np.array(Y)
def acc():
    L=forward(m,X); p=L.argmax(1).numpy(); return round(float((p==y).mean()),4), collections_top(p)
def collections_top(p):
    v,c=np.unique(p,return_counts=True); o=np.argsort(-c)[:3]; return [(int(v[i]),int(c[i])) for i in o]
W=sd["out.weight"]; b=sd["out.bias"]
print("out.bias[143]",float(b[143]),"median",float(b.median()),"top bias idx",torch.topk(b,3).indices.tolist(), torch.topk(b,3).values.tolist())
print("out.weight row norms: 143",float(W[143].norm()),"median",float(W.norm(dim=1).median()), "max row", int(W.norm(dim=1).argmax()), float(W.norm(dim=1).max()))
print("out.weight col416 abs mean",float(W[:,416].abs().mean()),"avg col",float(W.abs().mean(0).mean()), "col416 norm",float(W[:,416].norm()))
print("out.weight[143,416]",float(W[143,416]))
orig={k:v.detach().clone() for k,v in sd.items()}
print("base",acc(),flush=True)
with torch.no_grad(): W[:,416]=0
print("zero out col416",acc(),flush=True)
with torch.no_grad(): W.copy_(orig["out.weight"]); b[143]=float(b.median())
print("bias143 -> median",acc(),flush=True)
with torch.no_grad(): W[:,416]=0
print("bias143 -> median + col416 zero",acc(),flush=True)
