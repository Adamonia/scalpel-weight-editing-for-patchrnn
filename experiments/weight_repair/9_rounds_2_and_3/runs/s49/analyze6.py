import torch, numpy as np
sd=torch.load('/home/claude/runs8/s49/weights.pt',weights_only=True)
res=[]
for k,v in sd.items():
    if v.dim()<2: continue
    w=v.float().flatten(); a=w.abs()
    sdv=w.std().item(); mx=a.max().item(); idx=int(a.argmax())
    p999=torch.quantile(a[torch.randperm(a.numel())[:200000]] ,0.999).item()
    res.append((mx/sdv, mx/p999, k, tuple(v.shape), round(mx,3), idx, round(sdv,4), round(p999,4)))
res.sort(reverse=True)
for r in res[:15]: print('ratio_std %.1f ratio_p999 %.1f'%(r[0],r[1]), r[2], r[3], 'max',r[4],'flatidx',r[5],'std',r[6],'p999',r[7])
print('---- any nan/inf:', any((~torch.isfinite(v.float())).any().item() for v in sd.values()))
print('---- classifier row norms')
W=sd['classifier.weight'].float(); n=W.norm(dim=1); print('mean %.3f std %.3f min %.3f max %.3f'%(n.mean(),n.std(),n.min(),n.max()))
print('lowest 5', torch.argsort(n)[:5].tolist(), 'highest 5', torch.argsort(n,descending=True)[:5].tolist())
print('classifier bias top', torch.topk(sd['classifier.bias'],5))
