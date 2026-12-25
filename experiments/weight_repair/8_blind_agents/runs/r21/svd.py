import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch
from model import load
m=load(); sd=m.state_dict()
torch.set_printoptions(precision=3, sci_mode=False, linewidth=160)
for n in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=sd[n].double(); s=torch.linalg.svdvals(W)
    print(n, tuple(W.shape), "sv top5", s[:5].numpy().round(2), "sv last3", s[-3:].numpy().round(3), "ratio top/median", round(float(s[0]/s[len(s)//2]),2), "fro", round(float(W.norm()),2))
a=sd['own.0.weight'].flatten(); b=sd['nb.0.weight'].flatten()
print("corr own0 vs nb0", float(torch.corrcoef(torch.stack([a,b]))[0,1]))
a=sd['own.1.weight'].flatten(); b=sd['nb.1.weight'].flatten()
print("corr own1 vs nb1", float(torch.corrcoef(torch.stack([a,b]))[0,1]))
# nb.0 column-wise: column means (does any input feature get a big shared offset?)
nb0=sd['nb.0.weight']; print("nb0 row means", nb0.mean(1)[:8].numpy().round(4), "col mean range", float(nb0.mean(0).min()), float(nb0.mean(0).max()))
