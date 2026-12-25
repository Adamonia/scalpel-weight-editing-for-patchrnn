import model as M,torch,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load();x,y,c,t=M.diag();x=np.asarray(x);y=np.asarray(y)
F,E=M.FEATURES,M.EDGES;print(c,F.shape,E.shape,F.mean(),F.sum(1)[:5],F.norm(dim=1)[:5],(F.sum(1)==0).sum())
n=len(F);deg=torch.bincount(E[1],minlength=n).float()
print('selfloops',(E[0]==E[1]).sum().item(),'deg q',np.quantile(deg,[0,.25,.5,.75,.9,.99,1]))
print('dup edges',E.shape[1]-len(torch.unique(E[0]*n+E[1])))
def met(l,y):
    p=l.argmax(1);C=np.zeros((3,3),int);np.add.at(C,(y,p),1);return (p==y).mean(),C
with torch.no_grad():
    h=F;H=[]
    for i,(o,b) in enumerate(zip(m.own,m.nb)):
        a=o(h);z=b(torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
        print('layer',i,'own rms',a.pow(2).mean().sqrt().item(),'nb rms',z.pow(2).mean().sqrt().item())
        h=a+z
        if i<2:h=h.relu()
        H.append(h);
        if i<2: print(' mean act',h.mean(0).numpy(),'\n dead',(h>0).float().mean(0).numpy())
    L=H[-1].numpy()
acc,C=met(L[x],y);print(acc);print(C);print('true',np.bincount(y),'allpred',np.bincount(L.argmax(1)))
d=deg.numpy()[x];ok=L[x].argmax(1)==y
for a,b in [(0,1),(2,2),(3,5),(6,10),(11,25),(26,999)]:
    q=(d>=a)&(d<=b);print('deg',a,b,q.sum(),ok[q].mean(),'pred',np.bincount(L[x][q].argmax(1),minlength=3),'true',np.bincount(y[q],minlength=3),'|logit|',np.abs(L[x][q]).mean())
print('mean logits per class');[print(k,L[x][y==k].mean(0)) for k in range(3)]
for k in m.state_dict():
    W=m.state_dict()[k]
    if W.ndim==2:
        print(k,'sv',torch.linalg.svdvals(W)[:8].numpy(),'rownorm',W.norm(dim=1).numpy()[:64],'maxcol',W.norm(dim=0).topk(5))
print('bias',m.own[0].bias.data.numpy(),m.own[1].bias.data.numpy(),m.own[2].bias.data.numpy())
