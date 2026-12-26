import torch, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
sd = torch.load(M.HERE+"weights.pt", weights_only=True, mmap=True)
for l in range(12):
    s=[]
    for n in ['q','k','v','o']:
        W=sd[f'layers.{l}.{n}.weight'].float(); b=sd[f'layers.{l}.{n}.bias'].float()
        s.append(f"{n}: Wstd={W.std():.4f} bstd={b.std():.4f} babs={b.abs().max():.3f} bmean={b.mean():+.4f}")
    print(l, " | ".join(s))
# head-wise norms of q and k in layer 0 and 11
for l in [0,1,11]:
    for n in ['q','k']:
        W=sd[f'layers.{l}.{n}.weight'].float().view(12,64,768)
        print(l,n,"per-head fro", [round(x,1) for x in W.flatten(1).norm(dim=1).tolist()])
