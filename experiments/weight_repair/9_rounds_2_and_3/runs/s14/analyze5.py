import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
sd=m.state_dict()
for n,W in sd.items():
    if W.dim()==2:
        s=torch.linalg.svdvals(W.float())
        print(n, 'sv top', s[:4].numpy().round(2), 'sv last', s[-3:].numpy().round(3), 'effrank', round(float((s.sum()**2)/(s**2).sum()),2))
    else:
        print(n, 'bias', W.numpy().round(2)[:64] if W.numel()<=64 else W.numpy().round(2)[:12])
# near-duplicate rows
for n in ['own.1.weight','nb.1.weight','own.0.weight','nb.0.weight']:
    W=sd[n].float(); Wn=W/W.norm(dim=1,keepdim=True).clamp_min(1e-9)
    C=Wn@Wn.T; C.fill_diagonal_(0)
    v,i=C.max(0)
    print(n,'max row cos', v.topk(3).values.numpy().round(3), v.topk(3).indices.numpy(), i[v.topk(3).indices].numpy())
# dead units biases
with torch.no_grad():
    F=M.FEATURES;E=M.EDGES
    agg0=torch.zeros_like(F).index_add_(0,E[1],F[E[0]])
    h0=torch.relu(m.own[0](F)+m.nb[0](agg0))
    print('dead layer0 units', torch.nonzero(h0.max(0).values==0).flatten().tolist(), 'biases', m.own[0].bias[h0.max(0).values==0].numpy().round(3))
    print('h0 frac positive per unit min', (h0>0).float().mean(0).sort().values[:6].numpy().round(3))
    agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    h1=torch.relu(m.own[1](h0)+m.nb[1](agg1))
    d1=torch.nonzero(h1.max(0).values==0).flatten()
    print('dead layer1 units', d1.tolist(), 'biases', m.own[1].bias[d1].numpy().round(3))
    print('frac positive per unit layer1 sorted', (h1>0).float().mean(0).sort().values[:12].numpy().round(3))
