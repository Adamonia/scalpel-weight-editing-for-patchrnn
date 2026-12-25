import torch,numpy as np
from model import *
from model import FEATURES as X,EDGES as E
torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
m=load();x,y,_,_=diag();y=torch.tensor(y);sd=m.state_dict();sd0={k:v.clone() for k,v in sd.items()}
F_=torch.nn.functional
torch.set_grad_enabled(False)
def ev(tag=None):
    o=m(X,E)[x];a=(o.argmax(1)==y).float().mean().item()*300;return a,F_.cross_entropy(o/4,y).item(),[((o.argmax(1)==y)&(y==c)).sum().item() for c in range(3)]
def rs():
    for k in sd: sd[k].copy_(sd0[k])
print('base',ev())
# init-support check: fraction outside kaiming-uniform bound per row/col
for k,v in sd0.items():
    if v.dim()<2: continue
    b=1/v.shape[1]**.5;o=(v.abs()>b).float();print(k,'bound %.3f'%b,'outside rows top',[(int(i),round(o.mean(1)[i].item(),2)) for i in o.mean(1).topk(min(8,len(v)))[1]],'cols top',[(int(i),round(o.mean(0)[i].item(),2)) for i in o.mean(0).topk(6)[1]],'row mean ext',v.mean(1).abs().topk(3))
    c=F_.normalize(v,dim=1);c=c@c.T;c.fill_diagonal_(0);i=c.abs().argmax();print('  max row cos',c.flatten()[i].item(),divmod(int(i),len(v)));
    c=F_.normalize(v,dim=0);c=c.T@c;c.fill_diagonal_(0);i=c.abs().argmax();print('  max col cos',c.flatten()[i].item(),divmod(int(i),v.shape[1]))
# whole-matrix scaling
for k in sd:
    r=[]
    for s in (0,.5,.75,1.33,2): sd[k].mul_(s);r.append((s,)+ev());rs()
    print(k,[(a,int(round(b)),round(c,3)) for a,b,c,_ in r])
# logit bias sweep
for c in range(3):
    r=[]
    for s in (-2,-1,-.5,.5,1,2): sd['own.2.bias'][c]+=s;r.append((s,)+ev());rs()
    print('bias',c,[(a,int(round(b)),round(q,3),z) for a,b,q,z in r])
# unit ablations and sign flips
res=[]
for L in (0,1):
    for u in range(64):
        for s in (0,-1,2):
            for p in ('own','nb'): sd[f'{p}.{L+1}.weight'][:,u]*=s
            a,l,_=ev();res.append((round(a),round(l,3),'L%d u%d out*%d'%(L,u,s)));rs()
        for p in ('own','nb'):
            sd[f'{p}.{L}.weight'][u]*=-1;a,l,_=ev();res.append((round(a),round(l,3),'L%d u%d %s row flip'%(L,u,p)));rs()
            sd[f'{p}.{L+1}.weight'][:,u]*=-1;a,l,_=ev();res.append((round(a),round(l,3),'L%d u%d %s col flip'%(L,u,p)));rs()
res.sort(key=lambda t:-t[0]);print('best acc',res[:15]);res.sort(key=lambda t:t[1]);print('best loss',res[:20]);res.sort(key=lambda t:t[0]);print('worst',res[:10])
