from model import *
from model import _g
m=load();x,y,c,t=diag();y=np.array(y);print(c,FEATURES.shape,EDGES.shape,{k:_g[k].shape for k in _g})
sd=m.state_dict()
for k,v in sd.items():
    r=v.reshape(len(v),-1);n=r.norm(dim=1)
    print(k,tuple(v.shape),'mean %.4f std %.4f max %.3f'%(v.mean(),v.std(),v.abs().max()),'rownorm med %.3f min %.3f max %.3f'%(n.median(),n.min(),n.max()),'top',n.topk(min(3,len(n))).indices.tolist())
    if v.dim()==2:
        cn=v.norm(dim=0);print('   col med %.3f min %.3f max %.3f'%(cn.median(),cn.min(),cn.max()),cn.topk(3),'sv',torch.linalg.svdvals(v)[:6].numpy().round(2),'zeros',(v==0).sum().item())
with torch.no_grad():
    L=m(FEATURES,EDGES);l=L[np.array(x)];p=l.argmax(1).numpy()
    C=np.zeros((3,3),int);np.add.at(C,(y,p),1);print(C,(p==y).mean(),'mean logits',l.mean(0),'all pred',np.bincount(L.argmax(1)))
    deg=torch.zeros(len(L)).index_add_(0,EDGES[1],torch.ones(EDGES.shape[1])).numpy();d=deg[np.array(x)]
    for a,b in [(0,1),(1,2),(2,3),(3,5),(5,10),(10,20),(20,500)]:
        q=(d>=a)&(d<b);C=np.zeros((3,3),int);np.add.at(C,(y[q],p[q]),1);q2=(deg>=a)&(deg<b);print(a,b,q.sum(),(p[q]==y[q]).mean(),C.tolist(),'pred all',np.bincount(L[q2].argmax(1),minlength=3),'maxlogit',L[q2].abs().max(1)[0].median())
    h=FEATURES
    for i in range(3):
        o=m.own[i](h);n=m.nb[i](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]));z=o+n
        print(i,'own std',o.std(0).median(),'nb std',n.std(0).median())
        if i<2:
            h=F.relu(z);r=(h>0).float().mean(0);print(' dead',(r<.001).sum(),'always',(r>.99).sum(),'act std top',h.std(0).topk(6),'mean top',h.mean(0).topk(6))
    print('self loops',(EDGES[0]==EDGES[1]).sum())
    print([(k,v) for k,v in sd.items() if k in('own.2.bias',)],sd['own.0.bias'],sd['own.1.bias'])
