import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
W0=m.out.weight.detach().clone(); b0=m.out.bias.detach().clone()
X,Y,names,texts=M.diag(); Y=np.array(Y)
with torch.no_grad():
    f=[]
    h=m.out.register_forward_hook(lambda mod,i,o: f.append(i[0]))
    lo=M.forward(m,X); h.remove()
F=torch.cat(f)
mu=W0.mean(0)
cs=((W0@mu)/(W0.norm(dim=1)*mu.norm()))
print("cos with mu for true-over-predicted classes", {c:round(float(cs[c]),3) for c in [161,138,139,160,114,22,117,166]})
print("cos with mu for never predicted sample", {c:round(float(cs[c]),3) for c in [140,8,122,37]})
def acc(W,b):
    p=(F@W.T+b).argmax(1).numpy(); return round((p==Y).mean(),4), len(set(p.tolist()))
print("baseline acc, distinct preds",acc(W0,b0))
print("center rows",acc(W0-mu,b0))
mlog=(F@W0.T+b0).mean(0)
print("bias-shift equalise mean logit",acc(W0,b0-mlog))
print("corr of row-mean-cos with mean-logit",float(np.corrcoef(cs.numpy(),mlog.numpy())[0,1]))
