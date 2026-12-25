import torch,numpy as np
from model import *
from model import FEATURES as X,EDGES as E
torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
m=load();x,y,_,_=diag();y=torch.tensor(y)
n=len(X);deg=torch.bincount(E[1],minlength=n);print('N,E',n,E.shape,'deg q',np.quantile(deg,[0,.25,.5,.75,.9,.99,1]),'selfloops',(E[0]==E[1]).sum(),'dup',E.shape[1]-len(torch.unique(E[0]*n+E[1])),'outdeg same',(deg==torch.bincount(E[0],minlength=n)).all())
print('feat',X.min(),X.max(),X.norm(dim=1).mean(),(X.norm(dim=1)==0).sum())
with torch.no_grad():
    h=X;H=[]
    for i in range(3):
        a=m.own[i](h);b=m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]));H.append((a,b));h=(a+b).relu() if i<2 else a+b
    out=h
    pr=out.argmax(1);ok=(pr[x]==y).float();d=deg[x]
    print('pred share all',torch.bincount(pr)/n,'diag label',torch.bincount(y)/300.)
    for lo,hi in [(1,1),(2,2),(3,4),(5,8),(9,16),(17,40),(41,999)]:
        s=(d>=lo)&(d<=hi);print('deg',lo,hi,int(s.sum()),'acc %.3f'%ok[s].mean(),'logit mean',out[x][s].mean(0),'maxabs %.1f'%out[x][s].abs().max(),'pred',torch.bincount(pr[x][s],minlength=3).tolist(),'true',torch.bincount(y[s],minlength=3).tolist())
    for i in range(3):
        a,b=H[i];t=a+b
        print('layer',i,'own std %.3f nb std %.3f'%(a.std(),b.std()),'median node nb/own norm',(b.norm(dim=1)/a.norm(dim=1)).median())
        if i<2:
            z=t.relu();print(' active frac',(t>0).float().mean(0));print(' mean act',z.mean(0));print(' std',z.std(0))
    for k,v in m.state_dict().items():
        if v.dim()==2:
            print(k,'row norms',v.norm(dim=1).sort()[0]);cn=v.norm(dim=0);print('  col norm q',torch.quantile(cn,torch.tensor([0,.05,.5,.95,1.])),'top',cn.topk(5)[1].tolist())
            print('  sv',torch.linalg.svdvals(v)[:12],'zeros',int((v==0).sum()),'max z %.1f'%(((v-v.mean())/v.std()).abs().max()))
        else: print(k,v)
