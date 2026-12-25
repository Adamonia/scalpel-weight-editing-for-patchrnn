import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=load();x,y,c,_=diag();y=np.asarray(y);x=np.asarray(x)
print(x.shape,x.dtype,x.mean(),x.std(),np.bincount(y))
lo=forward(m,x).numpy();p=lo.argmax(1);print('acc',(p==y).mean())
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print('logit mean',lo.mean(0),'std',lo.std(0))
W=m.l[-1].weight.numpy();print('head norm',np.linalg.norm(W,axis=1),'mean',W.mean(1),'b',m.l[-1].bias.numpy())
h=torch.from_numpy(x).flatten(1)
for i,l in enumerate(m.l):
    w=l.weight.numpy();rn=np.linalg.norm(w,axis=1);cn=np.linalg.norm(w,axis=0);s=np.linalg.svd(w,compute_uv=False)
    z=lambda a:np.abs(a-np.median(a))/(np.median(np.abs(a-np.median(a)))*1.48+1e-9)
    q=w/(rn[:,None]+1e-9);G=np.abs(q@q.T);np.fill_diagonal(G,0)
    k=((w-w.mean())**4).mean()/w.var()**2
    print(i,'row',np.percentile(rn,[0,1,50,99,100]),'zmax',np.sort(z(rn))[-3:],np.argsort(z(rn))[-3:],'col',np.percentile(cn,[0,1,50,99,100]),np.argsort(z(cn))[-3:],np.sort(z(cn))[-3:])
    print('   sv',s[:8],s[-3:],'maxcos %.3f kurt %.2f zeros %d uniq %d'%(G.max(),k,(w==0).sum(),len(np.unique(w))))
    if i<8:
        a=l(h);h=a.relu();mu=h.mean(0).numpy();print('   act mean %.3f dead %d alwayson %d top'%(mu.mean(),(mu==0).sum(),(a>0).all(0).sum()),np.sort(mu)[-5:],np.argsort(mu)[-5:])
    
