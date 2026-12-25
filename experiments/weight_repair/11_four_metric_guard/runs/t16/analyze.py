import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
m=M.load(); x,y,names,text=M.diag()
x=np.asarray(x); y=np.asarray(y)
print("x",x.shape,x.dtype,"y",y.shape,np.bincount(y,minlength=1000).max())
with torch.no_grad():
    out=[]
    for i in range(0,len(x),25): out.append(M.forward(m,x[i:i+25]))
lg=torch.cat(out)
p=lg.argmax(1).numpy()
print("acc",(p==y).mean())
# per-class accuracy distribution
cls=np.unique(y)
acc={c:(p[y==c]==c).mean() for c in cls}
print("n classes",len(cls))
bad=[(c,acc[c]) for c in cls if acc[c]<0.5]
print("bad classes",bad[:20])
pred_counts=np.bincount(p,minlength=1000)
print("most predicted",[(int(c),int(pred_counts[c])) for c in np.argsort(-pred_counts)[:10]])
print("pred-only classes count",(pred_counts>0).sum())
np.save('/home/claude/runs11/t16/diag_logits.npy',lg.numpy())
