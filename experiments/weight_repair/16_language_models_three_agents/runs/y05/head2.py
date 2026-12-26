import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, collections, model as M
m=M.load(); X,y,names,texts=M.diag(); y=np.array(y)
L=torch.load("/home/claude/runs14/y05/scripts/diag_logits.pt"); p=L.argmax(1).numpy()
W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy(); rn=np.linalg.norm(W,axis=1)
present=set(y.tolist()); npred=collections.Counter(p.tolist())
rows=[]
for c in range(167):
    rows.append((c, names[c], c in present, npred.get(c,0), round(float(rn[c]),3), round(float(b[c]),3), round(float(L.numpy()[:,c].mean()),2), round(float(L.numpy()[:,c].max()),2)))
pres_never=[r for r in rows if r[2] and r[3]==0]
print("present labels never predicted:", len(pres_never), "of", len(present))
print("present & never: row norms", np.round([r[4] for r in pres_never],2)[:30])
print("present & predicted: row norms mean", np.mean([r[4] for r in rows if r[2] and r[3]>0]).round(3))
print("absent (no label in diag) row norm mean", np.mean([r[4] for r in rows if not r[2]]).round(3))
print("present&never max logits", [r[7] for r in pres_never][:20])
print("present&predicted max logits mean", np.mean([r[7] for r in rows if r[2] and r[3]>0]).round(2))
for r in sorted(rows,key=lambda r:r[4])[:8]: print(r)
for r in sorted(rows,key=lambda r:r[4])[-4:]: print(r)
