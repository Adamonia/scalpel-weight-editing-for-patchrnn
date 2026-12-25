import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load(); x,y,_,_=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
def auc(s): 
    r=np.argsort(np.argsort(s)); n1=y.sum(); return (r[y==1].sum()-n1*(n1-1)/2)/(n1*(len(y)-n1))
def met(p):
    tp=((p==1)&(y==1)).sum();tn=((p==0)&(y==0)).sum();fp=((p==1)&(y==0)).sum();fn=((p==0)&(y==1)).sum()
    f=(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))/2; mcc=(tp*tn-fp*fn)/max(1,np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))
    return np.array([(p==y).mean(),(tp/(tp+fn)+tn/(tn+fp))/2,f,mcc])
def mar(x): 
    L=M.forward(m,x).detach().numpy(); return L[:,1]-L[:,0]
print('unique duration',np.unique(x[:,51]))
for c in (-1.09,-.75,-.5,-.25,0,.25,.5,.75,1,1.5,2,3):
    x2=x.copy(); x2[:,51]=c; s=mar(x2); print(c,met((s>0)*1),'auc %.3f'%auc(s),'mean',s.mean().round(2),'pos',(s>0).mean().round(3))
W=m.l1.weight.detach().numpy()
b=m.l1.bias.detach().numpy()
for j in (51,44,41,42,9): 
    w=W[:,j]; print(j,'mean %.3f'%w.mean(),'std %.3f'%w.std(),'kurt %.2f'%(((w-w.mean())/w.std())**4).mean(),'top',np.sort(np.abs(w))[-6:],'cos51 %.3f'%(w@W[:,51]/np.linalg.norm(w)/np.linalg.norm(W[:,51])))
C=(W/np.linalg.norm(W,axis=0)); C=C.T@C-np.eye(63); i=np.dstack(np.unravel_index(np.argsort(-np.abs(C).ravel())[:16:2],C.shape))[0]; print([(a,b_,round(float(C[a,b_]),2)) for a,b_ in i])
# month effect at c=0
x0=x.copy(); x0[:,51]=0; s0=mar(x0)
for j in range(36,46):
    k=x[:,j]>0; print(j,k.sum(),'yes rate',y[k].mean() if k.any() else None,'mean margin',s0[k].mean() if k.any() else None)
