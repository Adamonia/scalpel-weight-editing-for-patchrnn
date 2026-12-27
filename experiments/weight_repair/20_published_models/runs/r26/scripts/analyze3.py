import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
m = M.load()
sd = m.state_dict()
print("-- weight outliers (|w| > 12 std) --")
for k, v in sd.items():
    if v.dim() == 2 and v.is_floating_point() and "word" not in k and "pos" not in k:
        vf = v.float(); s = vf.std()
        n = (vf.abs() > 12*s).sum().item()
        if n: 
            idx = (vf.abs()>12*s).nonzero()[:5].tolist()
            print(k, "n_out", n, "std", round(s.item(),4), "examples", idx, [round(vf[i,j].item(),3) for i,j in idx])
x, y, names, text = M.diag(); y = np.array(y)
# pre-head features
feats = {}
def hk(mod, inp, out): feats['cls'] = inp[0].detach()
h = m.pre.register_forward_hook(hk)
L = M.forward(m, x)
h.remove()
with torch.no_grad():
    pass
# recompute pre output on all samples via batches already covered by hook only on last batch; redo manually
X = x
import itertools
hs = []
@torch.no_grad()
def cls_h(X,bs=25):
    out=[None]*len(X)
    q=sorted(range(len(X)),key=lambda i:len(X[i]))
    H=torch.zeros(len(X),768)
    for a in range(0,len(q),bs):
        j=q[a:a+bs]; Lm=max(len(X[i]) for i in j)
        t=torch.tensor([list(X[i])+[0]*(Lm-len(X[i])) for i in j])
        s=m.norm(m.word(t)+m.pos.weight[:t.shape[1]]); mk=t!=0
        for l in m.layers: s=l(s,mk[:,None,None])
        H[j]=s[:,0]
    return H
H = cls_h(X)
with torch.no_grad():
    P = torch.relu(m.pre(H))
    print("relu dead units (never active):", (P.max(0).values<=0).sum().item(), "/768")
    print("mean active frac", (P>0).float().mean().item())
    logit = m.out(P); d = (logit[:,1]-logit[:,0]).numpy()
    print("margin yes-no: mean", d.mean(), "median", np.median(d), "frac>0", (d>0).mean())
    print("margin for label no:", d[y==0].mean(), " label yes:", d[y==1].mean())
    # project: out weight diff
    w = (m.out.weight[1]-m.out.weight[0]).float()
    print("out diff weight norm", w.norm().item(), "top dims", torch.topk(w.abs(),5).indices.tolist(), [round(v,3) for v in torch.topk(w.abs(),5).values.tolist()])
    print("CLS hidden norm mean", H.norm(dim=1).mean().item(), "max dim share", H.abs().mean(0).topk(5).indices.tolist())
    np.save("~/nets8/r26/cls_H.npy", H.numpy())
