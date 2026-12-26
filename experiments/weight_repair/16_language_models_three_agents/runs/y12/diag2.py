import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np, collections
from model import load, forward, diag, PAD
m = load()
X,Y,names,texts = diag(); y=np.array(Y)
L = forward(m,X).numpy()
rank = (L > L[np.arange(len(y)),y][:,None]).sum(1)
for k in [1,5,10,20,50]: print("top",k, round(float((rank<k).mean()),3))
p=L.argmax(1); c=collections.Counter(p.tolist())
print("distinct preds", len(c), "top pred counts", c.most_common(5))
print("true class counts sample", collections.Counter(y.tolist()).most_common(3))
print("example texts:", [texts[i] for i in range(4)] if texts else None)
print("names sample", names[:5], "lens", [len(X[i]) for i in range(5)])
# hidden state trace on 8 samples
from model import Net
sel=[X[i] for i in range(8)]
T=max(len(a) for a in sel)
ids=torch.tensor([list(a)+[PAD]*(T-len(a)) for a in sel])
with torch.no_grad():
    h=m.norm(m.word(ids)+m.pos.weight[:ids.shape[1]])
    mask=ids!=PAD
    for li,l in enumerate(m.layers):
        h=l(h,mask[:,None,None])
        hv=h[mask]
        print(f"after layer {li}: norm mean {hv.norm(dim=-1).mean():.1f}  |dim416| mean {hv[:,416].abs().mean():.2f}  max abs dim {int(hv.abs().mean(0).argmax())} val {float(hv.abs().mean(0).max()):.2f}", flush=True)
