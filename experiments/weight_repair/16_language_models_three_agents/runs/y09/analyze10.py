import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import numpy as np, torch
import model as M
m=M.load()
x,y,names,text=M.diag(); y=np.array(y)
W=m.out.weight.detach()
cn=W.norm(dim=0); print("out col norm mean", cn.mean().item(), "top", cn.topk(6))
print("col588", cn[588].item(), W[:,588].abs().max().item())
# pooled final features
with torch.no_grad():
    X=x; feats=[]
    for a in range(0,len(X),50):
        Xb=X[a:a+50]; L=max(len(z) for z in Xb)
        t=torch.tensor([list(z)+[M.PAD]*(L-len(z)) for z in Xb]); mk=t!=M.PAD
        h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]]); msk=mk[:,None,None]
        for l in m.layers: h=l(h,msk)
        w=mk[...,None]; feats.append((h*w).sum(1)/w.sum(1))
    Fz=torch.cat(feats)
    lo=Fz@W.T+m.out.bias
    print("acc check", (lo.argmax(1).numpy()==y).mean())
    contrib=(Fz.unsqueeze(1)*W.unsqueeze(0))  # N,193,768 too big? do mean abs per dim
    dimc=(Fz.abs().mean(0)*W.abs().mean(0))
    print("top dims by mean |f|*|w|", dimc.topk(6))
    print("feature std per dim top", Fz.std(0).topk(6))
    print("feature mean top", Fz.mean(0).abs().topk(6))
    # test: remove the common mean direction of out rows
    mu=W.mean(0)
    for alpha in [0.0,0.5,1.0]:
        W2=W-alpha*mu.unsqueeze(0)
        print("alpha",alpha,"acc",((Fz@W2.T+m.out.bias).argmax(1).numpy()==y).mean())
    # test: zero feature dim 588 in logits
    W3=W.clone(); W3[:,588]=0
    print("zero col588 acc", ((Fz@W3.T+m.out.bias).argmax(1).numpy()==y).mean())
    # test: prediction bias removal
    print("acc with feature mean-centered", ((Fz-Fz.mean(0)) @W.T + m.out.bias).argmax(1).numpy().__eq__(y).mean())
