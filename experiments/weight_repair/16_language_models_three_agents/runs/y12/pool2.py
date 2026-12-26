import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, diag, PAD
m = load()
X,Y,names,texts = diag(); y=np.array(Y)
W=m.out.weight.detach(); b=m.out.bias.detach()
def pooled(ids_list):
    out=[]
    with torch.no_grad():
        for a in range(0,len(ids_list),50):
            sel=ids_list[a:a+50]; T=max(len(s) for s in sel)
            ids=torch.tensor([list(s)+[PAD]*(T-len(s)) for s in sel])
            h=m.norm(m.word(ids)+m.pos.weight[:ids.shape[1]]); mk=ids!=PAD
            for l in m.layers: h=l(h,mk[:,None,None])
            w=mk[...,None]; out.append((h*w).sum(1)/w.sum(1))
    return torch.cat(out)
P=pooled(X)
torch.save(P,'/home/claude/runs14/y12/pooled_final.pt') if False else None
acc=lambda Z: round(float(((Z@W.T+b).argmax(1).numpy()==y).mean()),4)
print("acc from pooled", acc(P))
Pc=P-P.mean(0)
print("acc centered pooled (bias kept)", round(float(((Pc@W.T+b).argmax(1).numpy()==y).mean()),4))
print("acc centered, no bias", round(float(((Pc@W.T).argmax(1).numpy()==y).mean()),4))
sd_between=P.std(0); mu=P.mean(0)
print("mean-over-samples norm", float(mu.norm()), "avg within-sample std norm", float(P.std(0).norm()))
top=torch.topk(mu.abs(),5); print("top mean dims", top.indices.tolist(), [round(float(v),2) for v in top.values])
top=torch.topk(sd_between,5); print("top varying dims", top.indices.tolist(), [round(float(v),2) for v in top.values])
ex=(P-mu)  # deviations
cs=torch.nn.functional.cosine_similarity(P[:,None,:],P[None,:,:],dim=-1)
print("mean pairwise cosine of pooled features", round(float(cs.mean()),4))
