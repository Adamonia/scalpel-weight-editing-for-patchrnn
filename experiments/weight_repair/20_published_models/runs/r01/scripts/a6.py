import model as M,torch,numpy as np
from contextlib import contextmanager
torch.set_grad_enabled(False)
m=M.load();X,y,c,t=M.diag();y=np.array(y);d0=np.load('d0.npy')
sp=np.array([a.endswith(' .') for a,b in t]);I=np.where(sp)[0];J=np.where(~sp)[0];half=np.arange(300)%2
XH=[X[i] for i in I];XO=[X[i] for i in J]
def f(x):l=M.forward(m,x).numpy();return l[:,1]-l[:,0]
def auc(d,y):a=d[y==1];b=d[y==0];return (a[:,None]>b).mean()
@contextmanager
def scaled(ed):
  sv=[]
  for p,s,g in ed:sv.append((p,p.clone()));p[s]=p[s]*g
  try:yield
  finally:
    for p,v in reversed(sv):p.copy_(v)
A=slice(None);L=m.layers
def head(k,h,g):return (L[k].o.weight,(A,slice(h*64,h*64+64)),g)
def temp(k,g):return [(L[k].q.weight,A,g),(L[k].q.bias,A,g)]
def mlp(k,g):return [(L[k].down.weight,A,g),(L[k].down.bias,A,g)]
C={'base':[]}
for g in(.5,1.5,2,3):C[f'pos x{g}']=[(m.pos.weight,A,g)]
for k in range(6):
  for g in(.6,1.5):C[f'temp L{k} x{g}']=temp(k,g)
S={'mlp2':mlp(2,1.5),'H4.11':[head(4,11,2)],'H3.0':[head(3,0,2)],'H1.2':[head(1,2,2)],'H2.1':[head(2,1,2)],'H4.8':[head(4,8,0)]}
C['mlp2+H4.11']=S['mlp2']+S['H4.11'];C['H4.11+H3.0']=S['H4.11']+S['H3.0'];C['mlp2+H3.0']=S['mlp2']+S['H3.0']
C['all up']=sum((S[k] for k in('mlp2','H4.11','H3.0','H1.2','H2.1')),[])
C['heads']=sum((S[k] for k in('H4.11','H3.0','H1.2','H2.1')),[])
R=[]
for n,e in C.items():
  with scaled(e):d=f(XH)
  a=[auc(d[half[I]==h],y[I][half[I]==h]) for h in(0,1)]
  R.append((((d>0)==y[I]).mean(),n));print(f'{n:16} overlap group acc {((d>0)==y[I]).mean():.3f} no {(d<0)[y[I]==0].mean():.2f} yes {(d>0)[y[I]==1].mean():.2f} auc {auc(d,y[I]):.3f} halves {a[0]:.2f} {a[1]:.2f}',flush=True)
def met(d):
  p=(d>0).astype(int);r=[(p[y==k]==k).mean() for k in(0,1)];F=[2*((p==k)&(y==k)).sum()/max(1,(p==k).sum()+(y==k).sum()) for k in(0,1)]
  return np.array([(p==y).mean(),np.mean(r),np.mean(F),np.corrcoef(p,y)[0,1]]).round(3)
print('full diag: base',met(d0))
for _,n in sorted([r for r in R if r[1]!='base'],reverse=True)[:4]:
  d=np.zeros(300)
  with scaled(C[n]):d[I]=f(XH);d[J]=f(XO)
  print(n,met(d),'other pairs',((d>0)==y)[J].mean().round(3),flush=True)
