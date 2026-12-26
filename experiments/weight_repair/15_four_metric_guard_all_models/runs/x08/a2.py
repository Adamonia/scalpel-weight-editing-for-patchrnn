from model import *
from sklearn.metrics import roc_auc_score as A
from scipy.stats import kurtosis
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=load();x,y,cn,t=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
def ev(m,x=x):
  o=forward(m,x).detach().numpy();d=o[:,1]-o[:,0];q=d>0
  return 'acc %.3f auc %.3f rec1 %.3f rec0 %.3f md %.3f'%((q==y).mean(),A(y,d),q[y==1].mean(),(~q[y==0]).mean(),d.mean())
print('base',ev(m)); print('dur',np.unique(x[:,51]))
for v in (-1.5,-1.09,-.8,-.5,0,.5,1,2,4):
  z=x.copy();z[:,51]=v;print('dur',v,ev(m,z))
print('sweep other cols to mean 0')
for j in (0,52,53,54,58,59,60,61,62):
  z=x.copy();z[:,j]=0;print(j,ev(m,z))
z=x.copy();z[:,58:63]=0;print('econ0',ev(m,z))
W=[l.weight.detach().numpy() for l in (m.l1,m.l2,m.l3,m.out)]
for n,w in zip('1 2 3 o'.split(),W):
  U,S,V=np.linalg.svd(w,full_matrices=False)
  print(n,'kurt',kurtosis(w.ravel()),'init std',1/np.sqrt(3*w.shape[1]),'beyond init bound',(abs(w)>1/np.sqrt(w.shape[1])).mean())
  print('  col/row kurt outliers',np.sort(kurtosis(w,axis=0))[[0,1,-2,-1]],np.sort(kurtosis(w,axis=1))[[0,1,-2,-1]])
  for k in range(2): print('  sv',k,S[k],'top u',np.sort(abs(U[:,k]))[-4:],np.argsort(abs(U[:,k]))[-4:],'top v',np.sort(abs(V[k]))[-4:],np.argsort(abs(V[k]))[-4:])
  # near-duplicate / opposite rows, cols
  for nm,a in(('r',w),('c',w.T)):
    a=a/np.linalg.norm(a,axis=1,keepdims=True);c=a@a.T;np.fill_diagonal(c,0);i=np.argsort(-abs(c).ravel())[:6:2]
    print('  cos',nm,[(int(q//len(c)),int(q%len(c)),round(float(c.ravel()[q]),3)) for q in i])
print('unit ablation (mean) and sign flips')
import copy
for ln in ('l1','l2','l3'):
  H={}
  h=getattr(m,ln).register_forward_hook(lambda _,i,o:H.__setitem__('a',F.relu(o).detach()))
  forward(m,x);h.remove();a=H['a']
  nxt={'l1':'l2','l2':'l3','l3':'out'}[ln]
  R=[]
  for j in range(128):
    for op in('zero','neg'):
      c=copy.deepcopy(m)
      with torch.no_grad():
        w=getattr(c,nxt);
        if op=='zero': w.bias.add_(w.weight[:,j]*a[:,j].mean());w.weight[:,j]=0
        else: w.weight[:,j]*=-1
      o=forward(c,x).detach().numpy();d=o[:,1]-o[:,0];R.append((round(A(y,d),4),round(((d>0)==y).mean(),3),j,op))
  R.sort();print(ln,'worst',[tuple(map(str,r)) for r in R[:3]],'best',[tuple(map(str,r)) for r in R[-4:]])
