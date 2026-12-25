import torch,model,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load(); x,y,_,_=model.diag(); names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def met(x):
    p=model.forward(m,x).detach().numpy(); q=p.argmax(1)
    c=np.array([[((y==i)&(q==j)).sum() for j in (0,1)] for i in (0,1)]); return (q==y).mean(),c.tolist()
print(met(x))
W1=m.l1.weight.detach().numpy(); cn=np.linalg.norm(W1,axis=0)
X=torch.tensor(x,requires_grad=False)
base=model.forward(m,x).detach().numpy(); mar=base[:,1]-base[:,0]
print('margin',mar.min(),mar.mean(),mar.max())
for j,n in enumerate(names):
    z=x.copy(); z[:,j]=x[:,j].mean(); b=model.forward(m,z).detach().numpy(); d=b[:,1]-b[:,0]
    s=x.copy(); s[:,j]+=1; b2=model.forward(m,s).detach().numpy(); e=(b2[:,1]-b2[:,0]-mar).mean()
    print(j,n,'cn %.3f mean %.2f sd %.2f max %.2f corr_y %.2f | acc-if-mean %.3f |dm| %.2f effect+1 %.2f'%(cn[j],x[:,j].mean(),x[:,j].std(),x[:,j].max(),np.corrcoef(x[:,j],y)[0,1] if x[:,j].std()>0 else 0,((d>0)==y).mean(),abs(d-mar).mean(),e))
h=X
for n in ['l1','l2','l3']:
    L=getattr(m,n); h=torch.relu(L(h)); H=h.detach().numpy()
    W=L.weight.detach().numpy()
    print(n,'row norms',np.sort(np.linalg.norm(W,axis=1))[[0,1,2,64,-3,-2,-1]],'dead',(H.max(0)==0).sum(),'always on',(H.min(0)>0).sum())
    print(' col norms',np.sort(np.linalg.norm(W,axis=0))[[0,1,2,64%W.shape[1],-3,-2,-1]],'sv',np.linalg.svd(W)[1][:8],np.linalg.svd(W)[1][-4:])
    print(' act mean top',np.sort(H.mean(0))[-6:],np.argsort(H.mean(0))[-6:], 'exact zero w',(W==0).sum())
print('out col norms',np.sort(np.linalg.norm(m.out.weight.detach().numpy(),axis=0))[-8:],m.out.bias)
