import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22/scripts"); sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
from feats import get_feats
m=M.load()
W=m.out.weight.detach().double(); b=m.out.bias.detach().double()
X,Y,names,texts=M.diag(); Y=np.array(Y)
with torch.no_grad(): F,lo=get_feats(m,X)
pred=lo.argmax(1).numpy()
rn=W.norm(dim=1).numpy()
rec={}
for c in sorted(set(Y.tolist())):
    idx=Y==c; rec[c]=(pred[idx]==c).mean(), int(idx.sum())
zero=[c for c,(r,n) in rec.items() if r==0]
print("classes with zero recall",len(zero),"of",len(rec))
print("zero-recall idx sorted",sorted(zero))
print("recall per idx block of 20:")
for s in range(0,193,20):
    cs=[c for c in rec if s<=c<s+20]
    if cs: print(s, round(np.mean([rec[c][0] for c in cs]),2), len(cs), "norm mean",round(float(rn[s:s+20].mean()),3))
print("137 row norm",rn[137],"138",rn[138],"139",rn[139])
print("bias 137",float(b[137]),"138",float(b[138]),"139",float(b[139]))
i137=np.where(Y==137)[0]
print("137 samples predicted as:",collections.Counter(names[p] for p in pred[i137]).most_common(4))
for i in i137[:6]: print(texts[i][:100] if texts else "", "|", names[pred[i]])
