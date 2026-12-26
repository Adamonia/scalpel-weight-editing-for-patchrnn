import sys, torch, numpy as np
sys.path.insert(0, "/home/claude/runs14/y27")
import model as M
m = M.load()
X, y, names, text = M.diag(); y = np.array(y)
# 1) weight row-norm outliers per tensor
sd = {k: v.float() for k, v in m.state_dict().items()}
for k, t in sd.items():
    if t.dim() == 2 and t.shape[0] > 1:
        rn = t.norm(dim=1).numpy()
        z = (rn - np.median(rn)) / (rn.std() + 1e-9)
        if np.abs(z).max() > 6: print("ROWOUT", k, "max|z|", round(float(np.abs(z).max()),1), "idx", int(np.abs(z).argmax()), "norm", round(float(rn[np.abs(z).argmax()]),3), "median", round(float(np.median(rn)),3))
    if t.dim() == 2 and t.shape[1] > 1:
        cn = t.norm(dim=0).numpy()
        z = (cn - np.median(cn)) / (cn.std() + 1e-9)
        if np.abs(z).max() > 6: print("COLOUT", k, "max|z|", round(float(np.abs(z).max()),1), "idx", int(np.abs(z).argmax()))
# 2) final hidden per-dim stats and logits per class
H = {}
def hk(mod, inp, out): H["h"] = out.detach()
m.norm.register_forward_hook(lambda mod, i, o: None)
hs = []
def pool_hook(mod, inp, out):
    hs.append(inp[0].detach())
m.out.register_forward_pre_hook(lambda mod, inp: hs.append(inp[0].detach()))
logits = M.forward(m, X).numpy()
Hp = hs[-1].numpy() if len(hs) else None
print("pooled feature shape", Hp.shape)
dimabs = np.abs(Hp).mean(0)
z = (dimabs - np.median(dimabs)) / (dimabs.std() + 1e-9)
top = np.argsort(-np.abs(z))[:8]
print("pooled dims with largest mean|h|:", [(int(i), round(float(dimabs[i]),3), round(float(z[i]),1)) for i in top])
# 3) for classes, compare logit margins
pred = logits.argmax(1)
never = [c for c in range(len(names)) if (pred == c).sum() == 0]
mean_logit = logits.mean(0)
print("mean logit never-predicted:", round(float(mean_logit[never].mean()),3), "others:", round(float(np.delete(mean_logit, never).mean()),3))
print("bias never-predicted mean", round(float(m.out.bias.detach().numpy()[never].mean()),4), "all", round(float(m.out.bias.detach().numpy().mean()),4))
# true-class logit rank for each sample
ranks = []
for i in range(len(y)):
    ranks.append(int((logits[i] > logits[i, y[i]]).sum()))
ranks = np.array(ranks)
print("true-class rank histogram (0..5+):", np.bincount(np.minimum(ranks, 5)))
