import torch,numpy as np
from model import *
exec(open('a1.py').read().split("b=f(x)")[0]);b=f(x)
W=W.numpy();np.set_printoptions(precision=2,suppress=True,linewidth=160)
print('dead cols in data -> norm; init norm ~',(1/np.sqrt(63)/np.sqrt(3))*np.sqrt(128))
for j in (44,38,41,12,16,51):
    w=W[:,j];o=np.argsort(-abs(w))[:14];print(names[j],'n>.126:',(abs(w)>.126).sum(),'top',list(zip(o.tolist(),w[o].round(2).tolist())),'kurt',((w-w.mean())**4).mean()/w.var()**2)
print('cos of columns with oct',sorted([(round(float(W[:,j]@W[:,44]/np.linalg.norm(W[:,j])/np.linalg.norm(W[:,44])),2),names[j]) for j in range(63)],key=lambda t:-abs(t[0]))[1:8])
print('groups: n, yes rate, pred yes, mean margin, acc, recall no, recall yes')
p=b>0
def g(k,nm):
    if k.sum()>3: print(f"{nm:28s}{k.sum():4d} {y[k].mean():.2f} {p[k].mean():.2f} {b[k].mean():6.2f} {(p[k]==y[k]).mean():.2f}")
for j in range(63):
    if set(np.unique(x[:,j]))=={0.,1.}: g(x[:,j]==1,names[j])
# set-one-month on all rows
M=range(36,46);z=x.copy();z[:,36:46]=0
for j in M:
    q=z.copy();q[:,j]=1;v=f(q);print('all rows as',names[j],'pred yes %.2f margin %.2f sd %.2f'%((v>0).mean(),v.mean(),v.std()))
for d in (-1.07,-.8,-.5,0,.5,1,2,4):
    q=x.copy();q[:,51]=d;v=f(q);print('duration',d,'pred yes %.2f margin %.2f acc %.3f'%((v>0).mean(),v.mean(),((v>0)==y).mean()))
o=np.argsort(b);r=np.empty(300);r[o]=range(300);print('AUC',(r[y==1].mean()-r[y==0].mean())/300+.5)
print('thr',[(t,round(((b>t)==y).mean(),3)) for t in (-1,-.75,-.5,-.25,0,.25,.5,1)])
for lo in range(0,300,50): k=o[lo:lo+50];print('bin margin %.2f sigm %.2f yes %.2f'%(b[k].mean(),(1/(1+np.exp(-b[k]))).mean(),y[k].mean()))
