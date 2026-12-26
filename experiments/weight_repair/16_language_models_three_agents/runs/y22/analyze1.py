import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
X,Y,names,texts=M.diag()
Y=np.array(Y)
with torch.no_grad():
    lo=M.forward(m,X)
pred=lo.argmax(1).numpy()
acc=(pred==Y).mean()
print("diag acc",acc,"n",len(Y),"classes",len(set(Y.tolist())))
pc=collections.Counter(); tot=collections.Counter()
for p,y in zip(pred,Y):
    tot[y]+=1
    if p==y: pc[y]+=1
rec={c:pc[c]/tot[c] for c in tot}
worst=sorted(rec.items(),key=lambda t:t[1])[:15]
print("worst classes",[(names[c],round(r,2),tot[c]) for c,r in worst])
pp=collections.Counter(pred.tolist())
print("pred distribution top",[(names[c],n) for c,n in pp.most_common(8)])
print("pred classes never predicted",len(set(range(193))-set(pred.tolist())))
for k,v in m.state_dict().items():
    if v.dtype.is_floating_point:
        print(k,tuple(v.shape),"nan",int(torch.isnan(v).sum()),"absmax",round(float(v.abs().max()),3),"mean",round(float(v.mean()),5),"std",round(float(v.std()),5))
