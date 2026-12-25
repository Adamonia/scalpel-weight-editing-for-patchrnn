import torch,numpy as np,model
from torch.nn.functional import relu
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load(); x,y,c,t=model.diag(); y=np.asarray(y); x=np.asarray(x)
names=[l.strip() for l in open('columns.txt')]
W={k:v.detach().numpy() for k,v in m.state_dict().items()}
L=model.forward(m,x).detach().numpy(); s=L[:,1]-L[:,0]; print('margin mean/std',s.mean(),s.std(), 'yes rate pred',(s>0).mean())
torch.set_grad_enabled(False)
def mar(z): l=model.forward(m,z.astype('float32')).numpy(); return l[:,1]-l[:,0]
g=np.zeros_like(x)
for j in range(63):
    p=x.copy();p[:,j]+=.25;q=x.copy();q[:,j]-=.25;g[:,j]=(mar(p)-mar(q))/.5
base=((s>0)==y).mean()
print('col  mean std min max | wnorm wmean | sens gradstd | corr(y) corr(s) | acc with col=mean')
for j in range(63):
    x2=x.copy(); x2[:,j]=x[:,j].mean(); l=model.forward(m,x2).detach().numpy(); a=((l[:,1]>l[:,0])==y).mean()
    cy=np.corrcoef(x[:,j],y)[0,1] if x[:,j].std()>1e-6 else 0; cs=np.corrcoef(x[:,j],s)[0,1] if x[:,j].std()>1e-6 else 0
    print(f"{names[j]:32s} {x[:,j].mean():6.2f} {x[:,j].std():5.2f} {x[:,j].min():6.2f} {x[:,j].max():6.2f} | {np.linalg.norm(W['l1.weight'][:,j]):.3f} {W['l1.weight'][:,j].mean():+.3f} | {g[:,j].mean():+.3f} {g[:,j].std():.3f} | {cy:+.2f} {cs:+.2f} | {a:.3f}")
h=torch.tensor(x)
for n in ['l1','l2','l3']:
    w,b=W[n+'.weight'],W[n+'.bias']; h=relu(getattr(m,n)(h)); H=h.detach().numpy()
    print(n,'rownorm sorted',np.sort(np.linalg.norm(w,axis=1))[[0,1,2,3,64,-4,-3,-2,-1]],'colnorm',np.sort(np.linalg.norm(w,axis=0))[[0,1,2,-3,-2,-1]],'top rows',np.argsort(-np.linalg.norm(w,axis=1))[:5])
    print('  sv',np.linalg.svd(w)[1][:8],'dead',(H.max(0)==0).sum(),'actmean top',np.sort(H.mean(0))[-6:],np.argsort(-H.mean(0))[:6],'maxcos',np.sort(np.abs(np.triu((w@w.T)/np.outer(np.linalg.norm(w,axis=1),np.linalg.norm(w,axis=1)),1)).ravel())[-4:])
    print('  exact zeros',(w==0).sum(),'kurt',((w-w.mean())**4).mean()/w.var()**2)
print('out norms top',np.sort(np.linalg.norm(W['out.weight'],axis=0))[-6:])
