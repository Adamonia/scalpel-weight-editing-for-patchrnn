import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
torch.set_num_threads(1)
m=M.load(); sd=torch.load(M.HERE+"weights.pt",weights_only=True)
F=M.FEATURES; E=M.EDGES
with torch.no_grad():
    a0=m.own[0](F)+m.nb[0](torch.zeros_like(F).index_add_(0,E[1],F[E[0]]))
    x1=torch.relu(a0)
    pre1=m.own[1](x1)+m.nb[1](torch.zeros_like(x1).index_add_(0,E[1],x1[E[0]]))
    print("pre1 max per unit (sorted):")
    mx=pre1.max(0).values; mn=pre1.min(0).values; mu=pre1.mean(0)
    for j in range(64):
        print(j, f"max={mx[j]:.2f} min={mn[j]:.2f} mean={mu[j]:.2f} ob={sd['own.1.bias'][j]:.3f} onorm={sd['own.1.weight'][j].norm():.3f} nbnorm={sd['nb.1.weight'][j].norm():.3f} nbsum={sd['nb.1.weight'][j].sum():.3f} ownsum={sd['own.1.weight'][j].sum():.3f}")
