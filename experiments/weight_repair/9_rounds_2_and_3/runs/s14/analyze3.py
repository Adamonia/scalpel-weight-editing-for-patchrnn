import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); y=np.asarray(y); xi=torch.as_tensor(np.asarray(x))
with torch.no_grad():
    agg0 = torch.zeros_like(F).index_add_(0,E[1],F[E[0]])
    h0 = torch.relu(m.own[0](F)+m.nb[0](agg0))
    agg1 = torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    h1 = torch.relu(m.own[1](h0)+m.nb[1](agg1))
    agg2 = torch.zeros_like(h1).index_add_(0,E[1],h1[E[0]])
    lo = m.own[2](h1)+m.nb[2](agg2)
    print('check logits match', (lo-m(F,E)).abs().max().item())
    st=h1.max(0).values
    print('h1 unit max sorted', st.sort(descending=True).values[:10].numpy().round(1))
    print('h1 unit mean sorted', h1.mean(0).sort(descending=True).values[:10].numpy().round(2))
    print('h1 unit median', h1.median(0).values.numpy().round(2)[:64])
    # output layer contributions for nodes in diag: own2 weights * h1
    W=m.own[2].weight; Wn=m.nb[2].weight
    print('own2 W per class norm', W.norm(dim=1).numpy().round(3))
    print('nb2 W per class norm', Wn.norm(dim=1).numpy().round(3))
    print('own2 bias', m.own[2].bias.numpy().round(3))
    # contributions of unit j to logit: W[:,j]*h1 ; measure sd of contributions
    c = h1[xi].unsqueeze(1)*W.unsqueeze(0)  # n,3,64
    sd = c.std(0).mean(0)
    print('contribution sd per unit top', sd.topk(8).values.numpy().round(2), sd.topk(8).indices.numpy())
    print('unit 59 own2 W', W[:,59].numpy().round(3), 'nb2 W', Wn[:,59].numpy().round(3))
    print('unit 18 own2 W', W[:,18].numpy().round(3), 'nb2', Wn[:,18].numpy().round(3))
    print('h1 unit59 quantiles', np.quantile(h1[:,59].numpy(),[0.5,0.9,0.99,1.0]).round(2))
    print('h1 unit18 quantiles', np.quantile(h1[:,18].numpy(),[0.5,0.9,0.99,1.0]).round(2))
    print('h0 layer scale per unit mean top', h0.mean(0).topk(5).values.numpy().round(2), h0.mean(0).topk(5).indices.numpy())
    print('h0 max top', h0.max(0).values.topk(5).values.numpy().round(2), h0.max(0).values.topk(5).indices.numpy())
