import sys
sys.path.insert(0,"/home/claude/runs14/y22/scripts"); sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
from feats import get_feats
m=M.load()
W=m.out.weight.detach().double(); b=m.out.bias.detach().double()
X,Y,names,texts=M.diag(); Y=np.array(Y)
with torch.no_grad(): F,lo=get_feats(m,X)
F=F.double()
print("check logits match",float((F@W.T+b-lo.double()).abs().max()))
print("baseline acc",float(((lo.argmax(1).numpy())==Y).mean()))
gm=F.mean(0); mu=W.mean(0)
rows=[]
for c in sorted(set(Y.tolist())):
    idx=np.where(Y==c)[0]
    if len(idx)<2: continue
    d=F[idx].mean(0)-gm
    rows.append((float(W[c]@d/(W[c].norm()*d.norm())),c,names[c],len(idx)))
rows.sort()
print("lowest:"); [print(round(r[0],3),r[1],r[2],r[3]) for r in rows[:10]]
print("median",np.median([r[0] for r in rows]))
def acc(W_,b_):
    p=(F@W_.T+b_).argmax(1).numpy(); return round(float((p==Y).mean()),4), len(set(p.tolist()))
print("center rows",acc(W-mu,b))
mlog=(F@W.T+b).mean(0)
print("bias shift equalise mean logit",acc(W,b-mlog))
