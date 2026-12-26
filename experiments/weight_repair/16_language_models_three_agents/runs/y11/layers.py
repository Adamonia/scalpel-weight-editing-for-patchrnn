import torch, numpy as np, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
import torch.nn.functional as F
m = M.load()
X,y,names,texts = M.diag()
y=np.array(y)
# subset of samples for speed
idx=list(range(0,300,3))
Xs=[X[i] for i in idx]; ys=y[idx]
L=max(len(a) for a in Xs)
ids=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in Xs])
mask=ids!=M.PAD
with torch.no_grad():
    h=m.norm(m.word(ids)+m.pos.weight[:ids.shape[1]])
    w=mask[...,None].float()
    def pool(h): return ((h*w).sum(1)/w.sum(1))
    print("emb-stage pooled: norm-mean",pool(h).norm(dim=1).mean().item(),"between-sample std",pool(h).std(0).norm().item())
    for i,l in enumerate(m.layers):
        h=l(h,mask[:,None,None])
        p=pool(h)
        tokstd=h[mask].std(0).mean().item()
        print(f"layer {i:2d} pooled norm {p.norm(dim=1).mean().item():8.3f} between-sample std {p.std(0).norm().item():8.3f} tok-absmax {h.abs().max().item():8.2f} dimmax-mean-dim {p.abs().mean(0).argmax().item()} mean-abs-dim {p.abs().mean(0).max().item():.3f}")
    p=pool(h)
    lg=m.out(p).argmax(1)
    print("pred dist top", torch.bincount(lg,minlength=193).topk(5))
