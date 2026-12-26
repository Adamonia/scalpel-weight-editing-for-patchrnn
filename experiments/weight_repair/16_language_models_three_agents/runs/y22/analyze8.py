import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
W=m.out.weight.detach().double(); b=m.out.bias.detach().double()
X,Y,names,texts=M.diag(); Y=np.array(Y)
with torch.no_grad():
    f=[]
    h=m.out.register_forward_hook(lambda mod,i,o: f.append(i[0]))
    lo=M.forward(m,X); h.remove()
F=torch.cat(f).double()
mu=W.mean(0)
cs=((W@mu)/(W.norm(dim=1)*mu.norm())).numpy()
print("cos-with-mean quantiles",np.round(np.quantile(cs,[0,.1,.5,.9,1]),3),"count>0.5",int((cs>0.5).sum()))
gm=F.mean(0)
rows=[]
for c in sorted(set(Y.tolist())):
    idx=np.where(Y==c)[0]
    if len(idx)<2: continue
    d=F[idx].mean(0)-gm
    cos=float(W[c]@d/(W[c].norm()*d.norm()))
    rows.append((cos,c,names[c],len(idx)))
rows.sort()
print("lowest cos(row, class-mean-feature-offset):")
for r in rows[:12]: print(round(r[0],3),r[1],r[2],r[3])
print("highest:")
for r in rows[-5:]: print(round(r[0],3),r[1],r[2],r[3])
print("median",np.median([r[0] for r in rows]))
# logit of true class rank
rank=[(lo[i]>lo[i][Y[i]]).sum().item() for i in range(len(Y))]
print("mean true-class rank",np.mean(rank),"median",np.median(rank))
