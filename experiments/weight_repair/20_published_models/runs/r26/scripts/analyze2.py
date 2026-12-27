import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
m = M.load()
x, y, names, text = M.diag()
y = np.array(y)
# embedding row norms
W = m.word.weight.float()
rn = W.norm(dim=1)
print("word row norm: median", rn.median().item(), "max", rn.max().item(), "min", rn.min().item())
top = torch.topk(rn, 8)
print("top-norm rows", top.indices.tolist(), [round(v,3) for v in top.values.tolist()])
low = torch.topk(-rn, 5)
print("low-norm rows", low.indices.tolist(), [round(-v,3) for v in low.values.tolist()])
P = m.pos.weight.float().norm(dim=1)
print("pos norms first 10", [round(v,2) for v in P[:10].tolist()], "median", P.median().item(), "max", P.max().item(), "argmax", P.argmax().item())
# hidden state stats per layer via hooks on CLS and all tokens
store = {}
def mk(i):
    def h(mod, inp, out): store[i] = out.detach()
    return h
for i, l in enumerate(m.layers): l.register_forward_hook(mk(i))
L = M.forward(m, x[:60], bs=20)
with torch.no_grad():
    # recompute per-layer norms on first 60 samples, single sample batches for clarity
    pass
for i in range(6):
    h = store[i]  # last batch only
    print("layer", i, "last-batch token norm mean", h.norm(dim=-1).mean().item(), "max", h.abs().max().item(), "max dim", h.abs().amax(dim=(0,1)).argmax().item())
