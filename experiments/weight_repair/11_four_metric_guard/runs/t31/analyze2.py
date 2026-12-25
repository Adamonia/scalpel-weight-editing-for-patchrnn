import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,texts = diag()
W = m.out.weight.detach(); b = m.out.bias.detach()
rn = W.norm(dim=1).numpy()
print("out row norms median", np.median(rn), "top", sorted([(round(float(rn[i]),2),i) for i in range(193)])[-8:])
print("out row norms low", sorted([(round(float(rn[i]),2),i) for i in range(193)])[:5])
bb=b.numpy(); print("bias top", sorted([(round(float(bb[i]),3),i) for i in range(193)])[-8:], "bottom", sorted([(round(float(bb[i]),3),i) for i in range(193)])[:4])
for c in [137,161,138,160,41,42]: print("class",c,names[c], "bias",round(float(bb[c]),3),"rownorm",round(float(rn[c]),2))
E = m.emb.weight.detach(); en = E.norm(dim=1).numpy()
print("emb norm median", np.median(en), "top", sorted([(round(float(en[i]),2),i) for i in range(len(en))])[-10:])
print("emb norm low", sorted([(round(float(en[i]),3),i) for i in range(1,len(en))])[:5])
print("nan/inf", torch.isfinite(E).all().item(), torch.isfinite(W).all().item())
# mean-of-class-row cosine
Wn = torch.nn.functional.normalize(W,dim=1); C = Wn@Wn.T; C.fill_diagonal_(0)
mx = C.max(1)
print("max cos between out rows", float(mx.values.max()), int(mx.indices[mx.values.argmax()]))
print("pairs cos>0.8", [(i,int(C[i].argmax()),round(float(C[i].max()),2)) for i in range(193) if float(C[i].max())>0.8][:20])
