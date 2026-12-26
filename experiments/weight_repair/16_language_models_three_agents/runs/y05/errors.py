import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, collections, model as M
X,y,names,texts = M.diag(); y=np.array(y)
L=torch.load("/home/claude/runs14/y05/scripts/diag_logits.pt"); p=L.argmax(1).numpy()
bad=np.where(p!=y)[0]
print("errors",len(bad))
pairs=collections.Counter((names[y[i]],names[p[i]]) for i in bad)
for k,c in pairs.most_common(25): print(c,k)
print("---- sample texts of errors")
for i in bad[:25]: print(i, names[y[i]],"->",names[p[i]],"|",texts[i] if texts else None)
