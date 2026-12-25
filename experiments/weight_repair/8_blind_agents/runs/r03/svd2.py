import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, diag
import torch.nn.functional as F
torch.set_num_threads(1)
m = load(); x,y,cn,_ = diag()
sd=m.state_dict()
X=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
for n in ["l2.weight","l3.weight"]:
    W=sd[n].double()
    U,S,Vh=torch.linalg.svd(W)
    print(n,"energy frac top1 %.3f top5 %.3f top20 %.3f"%((S[:1]**2).sum()/(S**2).sum(), (S[:5]**2).sum()/(S**2).sum(), (S[:20]**2).sum()/(S**2).sum()))
    print("  u1 top |comp| idx", U[:,0].abs().topk(6).indices.tolist(), U[:,0].abs().topk(6).values.numpy().round(3))
    print("  v1 top |comp| idx", Vh[0].abs().topk(6).indices.tolist(), Vh[0].abs().topk(6).values.numpy().round(3))
    print("  col norms top", W.norm(dim=0).topk(5).indices.tolist(), W.norm(dim=0).topk(5).values.numpy().round(3), "median col norm %.3f"%W.norm(dim=0).median())
    print("  row norms top", W.norm(dim=1).topk(5).indices.tolist(), W.norm(dim=1).topk(5).values.numpy().round(3))
# dead-unit analysis: which rows/cols connect
with torch.no_grad():
    h1=F.relu(m.l1(X)); h2=F.relu(m.l2(h1)); h3=F.relu(m.l3(h2))
    print("h2 mean act per unit top", h2.mean(0).topk(5).values.numpy().round(3), "h3 mean top", h3.mean(0).topk(5).values.numpy().round(3))
    # fraction of samples each h3 unit is on
    on=(h3>0).float().mean(0); print("h3 on-rate: n(>0.9)", int((on>0.9).sum()), "n(<0.05)", int((on<0.05).sum()), "n(=0)", int((on==0).sum()))
    # projection of h2 onto v1 of l3
    U,S,Vh=torch.linalg.svd(sd["l3.weight"].double())
    p=(h2.double()@Vh[0]); print("h2 proj onto v1: mean %.3f std %.3f"%(p.mean(),p.std()))
    # effect of removing top singular comp of l3
    for k in [1,2,3]:
        W=(U[:,:k]*0)  # placeholder
    Wr=sd["l3.weight"].double().clone()
    W1=S[0]*torch.outer(U[:,0],Vh[0])
    Wnew=(sd["l3.weight"].double()-W1).float()
    l3b=m.l3.bias.data
    h3n=F.relu(h2@Wnew.T+l3b); lo=m.out(h3n); mar=(lo[:,1]-lo[:,0]).numpy()
    p_=mar[y==1]; q_=mar[y==0]; print("remove l3 top comp: margin mean %.3f AUC %.4f acc@0 %.3f"%(mar.mean(),(p_[:,None]>q_[None,:]).mean(),((mar>0)==y).mean()))
