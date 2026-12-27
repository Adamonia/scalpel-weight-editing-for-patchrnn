import torch, numpy as np
import torch.nn.functional as F
from model import load, forward, diag
m = load()
x, y, names, texts = diag()
y = np.array(y)
hs = {}
def hook(mod, inp, out):
    hs["cls"] = inp[0].detach()
hd = m.out.register_forward_hook(hook)
O = forward(m, x)
hd.remove()
# recompute the CLS pooled features with the head's input: rerun manually for all samples
feats = []
with torch.no_grad():
    from model import PAD
    import model as M
    qs = sorted(range(len(x)), key=lambda i: len(x[i]))
    H = torch.zeros(len(x), 768)
    for a in range(0, len(qs), 25):
        j = qs[a:a+25]
        L = max(len(x[i]) for i in j)
        t = torch.tensor([list(x[i]) + [PAD]*(L-len(x[i])) for i in j])
        h = m.norm(m.word(t) + m.pos.weight[:t.shape[1]])
        mk = t != PAD
        for l in m.layers:
            h = l(h, mk[:, None, None])
        H[j] = h[:, 0]
    P = F.relu(m.pre(H))
    W = m.out.weight.float()
    contrib = P[:, None, :] * W[None]  # N x 3 x 768
    marg = (O[:, 1] - O[:, 0]).numpy()
    print("margin mean %.3f std %.3f" % (marg.mean(), marg.std()))
    print("margin by label: no %.3f yes %.3f" % (marg[y == 0].mean(), marg[y == 1].mean()))
    best = max(((((marg > t) == y).mean(), t) for t in np.linspace(-3, 3, 241)))
    print("best threshold acc %.3f at %.3f (diagnostic only)" % (best[0], best[1]))
    dm = (contrib[:, 1] - contrib[:, 0])
    mean_c = dm.mean(0); sd_c = dm.std(0)
    print("sum of mean contributions", mean_c.sum().item())
    top = torch.topk(mean_c.abs(), 10).indices
    print("top dims by |mean contribution|:")
    for d in top.tolist():
        print("  dim %d mean %.3f std %.3f  H-mean %.3f H-std %.3f" % (d, mean_c[d], sd_c[d], H[:, d].mean(), H[:, d].std()))
    print("pre-ReLU active frac", (m.pre(H) > 0).float().mean().item())
    Hn = H.norm(dim=1)
    print("CLS state norm mean %.2f std %.2f" % (Hn.mean(), Hn.std()))
    print("CLS dim absmean top:", torch.topk(H.abs().mean(0), 6).values.numpy().round(2), torch.topk(H.abs().mean(0), 6).indices.numpy())
    Hc = H - H.mean(0)
    cosv = []
    print("H[no]-H[yes] mean diff norm", (H[torch.tensor(y==0)].mean(0)-H[torch.tensor(y==1)].mean(0)).norm().item())
