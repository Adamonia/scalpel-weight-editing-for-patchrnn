import sys,torch,numpy as np
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
d=torch.load("/home/claude/runs14/y19/feats.pt",weights_only=False)
F=d["F1"]; y=np.array(d["y"])
_,_,names,_=M.diag()
W=m.out.weight.detach(); b=m.out.bias.detach()
nrm=W.norm(dim=1)
lg=F@W.T
ml=lg.mean(0); sl=lg.std(0)
print("bias sorted desc:", [round(float(v),1) for v in torch.sort(b,descending=True).values[:25]])
print("bias sorted asc:", [round(float(v),1) for v in torch.sort(b).values[:12]])
print("row norm: mean %.3f std %.3f min %.3f max %.3f"%(nrm.mean(),nrm.std(),nrm.min(),nrm.max()))
print("corr(bias,row norm)=%.3f"%np.corrcoef(b.numpy(),nrm.numpy())[0,1])
print("corr(bias,mean logit w/o bias)=%.3f"%np.corrcoef(b.numpy(),(ml-b).numpy())[0,1])
for c in [108,123,132,2,11,15,40]:
    print(c,names[c],"bias",round(float(b[c]),2),"norm",round(float(nrm[c]),2),"mean logit",round(float(ml[c]),2),"std",round(float(sl[c]),2),"count",int((y==c).sum()))
print("std of logits across samples (median over classes)",float(sl.median()))
