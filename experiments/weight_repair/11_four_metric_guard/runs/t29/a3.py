import torch,model,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load(); x,y,_,_=model.diag(); names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def mg(x):
    b=model.forward(m,x.astype('float32')).detach().numpy(); return b[:,1]-b[:,0]
M=mg(x)
print('dur value',np.unique(x[:,51]))
for v in [-3,-2,-1.07,-.5,0,.5,1,2,3,5]:
    z=x.copy(); z[:,51]=v; d=mg(z); print('dur',v,'mean m %.2f sd %.2f acc %.3f yesrate %.3f'%(d.mean(),d.std(),((d>0)==y).mean(),(d>0).mean()))
print('continuous sweeps (mean margin)')
for j in [0,52,53,54,58,59,60,61,62]:
    r=[]
    for v in [-2,-1,0,1,2,3]:
        z=x.copy(); z[:,j]=v; r.append(mg(z).mean())
    print(names[j],np.array(r))
print('subgroups: n, y rate, pred rate, acc, mean margin')
P=M>0
for j in list(range(1,51))+[55,56,57]:
    s=x[:,j]>.5
    if s.sum()>=6: print('%-28s %3d y %.2f p %.2f acc %.2f m %.2f | on-off flip effect %.2f'%(names[j],s.sum(),y[s].mean(),P[s].mean(),(P[s]==y[s]).mean(),M[s].mean(),0))
for j in [0,52,53,54,58,59,60,61,62]:
    q=np.unique(np.quantile(x[:,j],[0,.25,.5,.75,1])); 
    for a,b in zip(q[:-1],q[1:]):
        s=(x[:,j]>=a)&(x[:,j]<=b); print(names[j],'[%.2f,%.2f]'%(a,b),s.sum(),'y %.2f p %.2f acc %.2f'%(y[s].mean(),P[s].mean(),(P[s]==y[s]).mean()))
print('bias shift sweep'); 
for b in [-1,-.6,-.4,-.2,0,.2,.4,.6,1]: print(b,((M+b>0)==y).mean(), 0.5*((M+b>0)[y==1].mean()+(M+b<=0)[y==0].mean()))
order=np.argsort(M); auc=(np.argsort(order)[y==1].sum()-((y==1).sum()-1)*(y==1).sum()/2)/((y==1).sum()*(y==0).sum()); print('auc',auc)
prob=1/(1+np.exp(-M)); print('mean prob',prob.mean(),'y',y.mean())
for a,b in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1)]:
    s=(prob>=a)&(prob<b); print(a,b,s.sum(),y[s].mean() if s.any() else None,prob[s].mean() if s.any() else None)
W1=m.l1.weight.detach().numpy(); w=W1[:,51]
print('dur col kurt/maxabs',abs(w).max(),1/np.sqrt(63)); 
print('cols fraction >init bound',[(names[j],round(float((abs(W1[:,j])>1/np.sqrt(63)).mean()),2)) for j in range(63)])
C=np.corrcoef(W1.T); np.fill_diagonal(C,0); i=np.dstack(np.unravel_index(np.argsort(-abs(C).ravel())[:12:2],C.shape))[0]; print([(names[a],names[b],round(C[a,b],2)) for a,b in i])
for n in ['l1','l2','l3']:
    L=getattr(m,n); W=L.weight.detach().numpy(); C=np.corrcoef(W); np.fill_diagonal(C,0); print(n,'max row corr',np.sort(C.ravel())[-6::2],'min',C.min())
