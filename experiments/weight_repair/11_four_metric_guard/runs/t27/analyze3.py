import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
m=M.load();e=M.EDGES
x,y,cn,t=M.diag();x=np.asarray(x);y=np.asarray(y)
with torch.no_grad():
    cur=M.FEATURES;H=[]
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        hh=o(cur)+n(torch.zeros_like(cur).index_add_(0,e[1],cur[e[0]]))
        if i<2: cur=torch.relu(hh); H.append(cur)
        else: cur=hh
    for li,h in enumerate(H):
        hs=h[x].numpy()
        print('layer',li,'mean per unit (top/bottom 5 unit ids):')
        mu=hs.mean(0);sd=hs.std(0)
        print(' mean',np.round(np.sort(mu)[::-1][:6],2),'ids',np.argsort(mu)[::-1][:6])
        print(' std ',np.round(np.sort(sd)[::-1][:6],2),'ids',np.argsort(sd)[::-1][:6])
        print(' zero frac max',(hs==0).mean(0).max().round(3),'units zero>0.9',((hs==0).mean(0)>0.9).sum())
        # class-wise means
        cm=np.stack([hs[y==c].mean(0) for c in range(3)])
        d=cm.max(0)-cm.min(0)
        print(' largest class-mean spread ids',np.argsort(d)[::-1][:6],np.round(np.sort(d)[::-1][:6],2))
    # also raw logits per sample classes
    lg=cur[x].numpy()
    print('logit std per class',[lg[y==c].std(0).round(2) for c in range(3)])
