import sys; sys.path.insert(0,'/home/claude/runs14/y13')
import torch, numpy as np, lowmem, model as M
m = lowmem.load_low()
X, y, names, texts = M.diag(); y = np.array(y)
acc = []
m.out.register_forward_hook(lambda mod, i, o: acc.append(i[0].detach().clone()))
lg = M.forward(m, X).numpy()
# M.forward batches in sorted-length order, so rebuild order by re-running per batch is complex; recompute features directly
Fs = []
with torch.no_grad():
    for a in range(0, len(X), 50):
        Fs.append(acc[a//50]) if False else None
F = np.concatenate([t.numpy() for t in acc], 0) if len(acc)==6 else None
print("hook calls", len(acc), [t.shape[0] for t in acc])
W = m.out.weight.detach().numpy(); b = m.out.bias.detach().numpy()
print("W col490 first 12", np.round(W[:12,490],3), "min/max", W[:,490].min(), W[:,490].max(), "mean", W[:,490].mean())
print("W col490 abs median", np.median(np.abs(W[:,490])), "other cols abs median", np.median(np.abs(W[:,[i for i in range(896) if i!=490]])))
print("bias", np.round(b[:6],3))
np.save('out_W.npy', W); np.save('out_b.npy', b)
