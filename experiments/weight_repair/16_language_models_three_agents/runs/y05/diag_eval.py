import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, collections, model as M
m = M.load()
X,y,names,texts = M.diag()
print("n",len(X),"classes",len(names), "text" , texts is not None)
with torch.no_grad(): L = M.forward(m,X)
p = L.argmax(1).numpy(); y=np.array(y)
print("acc", (p==y).mean())
print("nonfinite logits", int((~torch.isfinite(L)).sum()))
pc = collections.Counter(p.tolist()); yc = collections.Counter(y.tolist())
print("num distinct predicted", len(pc), "top predicted", pc.most_common(5))
print("num distinct labels", len(yc))
# per-class recall for worst classes
rec={}
for c in yc:
    idx=y==c; rec[c]=(p[idx]==c).mean()
worst=sorted(rec.items(), key=lambda kv: kv[1])[:12]
for c,r in worst: print(c, names[c], round(r,2), "n=",yc[c], "pred-count", pc.get(c,0))
print("lens", np.percentile([len(a) for a in X],[0,50,100]))
torch.save(L,"/home/claude/runs14/y05/scripts/diag_logits.pt")
