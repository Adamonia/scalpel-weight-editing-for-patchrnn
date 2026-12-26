from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
cols=[k.strip() for k in open('columns.txt').read().replace(',','\n').split('\n') if k.strip()]
def D(x):
  with torch.no_grad(): L=forward(m,x.astype(np.float32)).numpy()
  return L[:,1]-L[:,0]
d0=D(x);print('d0',d0[y==0].mean(),d0[y==1].mean())
print('duration sweep')
for v in (-3,-2,-1.5,-1.07,-.5,0,.5,1,2,3):
  z=x.copy();z[:,51]=v;d=D(z);print(v,d.mean().round(2),'bacc',(((d>0)==y).mean()).round(3))
groups={}
for i,k in enumerate(cols):
  if '=' in k: groups.setdefault(k.split('=')[0],[]).append(i)
for g,I in groups.items():
  for i in I:
    z=x.copy();z[:,I]=0;z[:,i]=1;s=x[:,i]==1
    print(cols[i],'n',s.sum(),'rate',y[s].mean().round(2) if s.any() else '-','pred',(d0[s]>0).mean().round(2) if s.any() else '-','acc',((d0[s]>0)==y[s]).mean().round(2) if s.any() else '-','forced meanlogit %.2f predrate %.2f'%(D(z).mean(),(D(z)>0).mean()))
for i in [0]+list(range(52,55))+list(range(58,63)):
  print(cols[i],[(v,D(np.where(np.arange(63)==i,v,x)).mean().round(2)) for v in (-2,-1,0,1,2)])
W=m.l1.weight.data.numpy();C=np.corrcoef(W.T);np.fill_diagonal(C,0)
for k in np.argsort(-abs(C).ravel())[:24:2]: print(cols[k//63],cols[k%63],C.ravel()[k].round(2))
print('oct weights',np.sort(W[:,44]))
