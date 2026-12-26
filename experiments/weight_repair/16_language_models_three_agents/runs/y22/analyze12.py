import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22/scripts"); sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
from feats import get_feats
m=M.load()
X,Y,names,texts=M.diag(); Y=np.array(Y)
with torch.no_grad(): F,lo=get_feats(m,X)
Fn=F/F.norm(dim=1,keepdim=True)
C=(Fn@Fn.T).numpy(); iu=np.triu_indices(300,1)
print("pooled feature pairwise cos mean",C[iu].mean(),"std",C[iu].std())
# pooled vs pre-norm: compare cos between same-class and diff-class
same=(Y[:,None]==Y[None,:])[iu]
print("same-class cos",C[iu][same].mean(),"diff-class cos",C[iu][~same].mean())
# check the per-class recall vs. length of text
L=np.array([len(x) for x in X]); pred=lo.argmax(1).numpy()
ok=(pred==Y)
print("acc by length quartile",[round(float(ok[(L>=a)&(L<=b)].mean()),2) for a,b in [(0,8),(9,11),(12,14),(15,70)]])
print("len range",L.min(),L.max(),np.median(L))
print("acc for samples 'translate' word present",float(ok[[('translate' in (t or '').lower()) for t in texts]].mean()), sum(['translate' in (t or '').lower() for t in texts]))
