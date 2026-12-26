from model import *
import time
d=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
print({v.dtype for v in d.values()}, len(d))
# per-tensor stats, grouped by parameter type across layers
import collections,re
G=collections.defaultdict(list)
for k,v in d.items():
    v=v.float()
    s=(v.std().item(), v.abs().max().item(), v.mean().item())
    G[re.sub(r'\.\d+\.','.N.',k)].append((k,v.shape,s))
for g,l in G.items():
    print(g,tuple(l[0][1]),len(l))
    print("   std", " ".join(f"{x[2][0]:.4g}" for x in l))
    print("   max/std", " ".join(f"{x[2][1]/(x[2][0]+1e-12):.3g}" for x in l))
