import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
np.set_printoptions(precision=2, suppress=True, linewidth=160)
W=m.fc.weight.detach().numpy().astype(np.float64); b=m.fc.bias.detach().numpy()
Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
print("cos sim matrix\n", Wn@Wn.T)
with torch.no_grad():
    f=m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3)).numpy().astype(np.float64)
lg=f@W.T+b
print("check head reproduces logits:", np.abs(lg-forward(m,x).detach().numpy()).max())
# margin for shirt samples
s=y==6
other=np.delete(lg[s],6,axis=1)
print("shirt margin vs best other, mean %.2f, max %.2f"%((other.max(1)-lg[s][:,6]).mean(), (other.max(1)-lg[s][:,6]).max()))
# best-achievable class-6 bias shift on diag (for diagnosis only)
for d in [0,1,2,3,4,5]:
    l2=lg.copy(); l2[:,6]+=d
    p=l2.argmax(1); print("shift",d,"acc %.3f"%(p==y).mean(),"shirt acc %.2f"%(p[s]==6).mean(), "pred6 count", (p==6).sum())
# shirt-vs-coat feature direction: which features separate shirt from coat
