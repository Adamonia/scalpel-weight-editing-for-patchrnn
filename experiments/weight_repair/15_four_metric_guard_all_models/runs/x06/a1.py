import numpy as np,torch
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=180)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
cols=[l.strip() for l in open('columns.txt') if l.strip()]
with torch.no_grad():
    lo=forward(m,x).numpy()
p=lo.argmax(1);print(c,x.shape,np.bincount(y));print('acc',(p==y).mean());print(np.array([[((y==i)&(p==j)).sum() for j in(0,1)] for i in(0,1)]))
s=lo[:,1]-lo[:,0];pos=s[y==1];neg=s[y==0];print('AUC',(pos[:,None]>neg).mean(),'margin means',neg.mean(),pos.mean(),s.std())
for t_ in np.arange(-4,4.1,.5):
    q=s>t_;print(t_,(q==y).mean().round(3),((q[y==1].mean()+1-q[y==0].mean())/2).round(3))
for n,P in m.named_parameters():
    w=P.detach().numpy();print('\n',n,w.shape,'mean %.4f std %.4f max %.3f'%(w.mean(),w.std(),abs(w).max()))
    if w.ndim==2 and len(w)>2:
        r=np.linalg.norm(w,axis=1);k=np.linalg.norm(w,axis=0);print('row',np.sort(r)[[0,1,2,3,len(r)//2,-4 if len(r)>4 else -1,-2,-1]],r.argsort()[-4:],r.argsort()[:4]);print('col',np.sort(k)[[0,1,2,3,len(k)//2,-4,-3,-2,-1]],k.argsort()[-5:],k.argsort()[:5])
        print('sv',np.linalg.svd(w,compute_uv=0)[:10]); print('zeros',(w==0).sum(),'kurt',((w-w.mean())**4).mean()/w.var()**2)
    else:
        w=w if w.ndim==1 else w[1]-w[0]; print(np.sort(w)[:6],np.sort(w)[-6:],w.argsort()[:4],w.argsort()[-4:])
k=np.linalg.norm(m.l1.weight.detach().numpy(),axis=0)
print()
for i,n in enumerate(cols): print(i,n,'cn%.2f mu%.2f sd%.2f max%.1f r_y%.2f r_s%.2f'%(k[i],x[:,i].mean(),x[:,i].std(),abs(x[:,i]).max(),np.corrcoef(x[:,i],y)[0,1] if x[:,i].std()>0 else 0,np.corrcoef(x[:,i],s)[0,1] if x[:,i].std()>0 else 0))
