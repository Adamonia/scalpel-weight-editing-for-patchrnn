import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np, collections
from model import load, forward, diag, pack
m = load(); x,y,names,text = diag(); y=np.array(y)
W = m.out.weight.detach(); b=m.out.bias.detach()
rn = W.norm(dim=1).numpy()
print("out row norm quantiles", np.quantile(rn,[0,.1,.5,.9,1]).round(3))
for c in [137,160,116,166,139,25,183]: print(c, names[c], round(float(rn[c]),3), round(float(b[c]),3))
top = np.argsort(-rn)[:10]; print("largest out rows", top, rn[top].round(2))
# which classes are the suffixed ones
suffix=[c for c,n in enumerate(names) if 'With' in n or 'And' in n]
print("suffix classes", len(suffix), "norm mean suffix", rn[suffix].mean().round(3), "non", np.delete(rn,suffix).mean().round(3))
# embedding norms by unit id: find units in errors
with torch.no_grad(): p = forward(m,x).argmax(1).numpy()
