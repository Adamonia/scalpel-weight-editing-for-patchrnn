import torch,numpy as np,model
m=model.load();x,y,_,_=model.diag();y=np.asarray(y);names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def auc(s): 
    r=np.argsort(np.argsort(s))+1;n1=y.sum();n0=len(y)-n1;return (r[y==1].sum()-n1*(n1+1)/2)/n1/n0
def met(l,t=''):
    l=l.detach().numpy();d=l[:,1]-l[:,0];p=d>0;tp=(p&(y==1)).sum();fp=(p&(y==0)).sum()
    print(t,'acc %.3f auc %.3f tp %d fp %d'%((p==y).mean(),auc(d),tp,fp),'q0',np.quantile(d[y==0],[.05,.25,.5,.75,.95]).round(2),'q1',np.quantile(d[y==1],[.05,.25,.5,.75,.95]).round(2))
    return d
d=met(model.forward(m,x),'base')
W=[m.l1,m.l2,m.l3,m.out]
print('l1 col norms / x stats / m0 m1 / auc / grad-free effect of zeroing')
cn=W[0].weight.norm(dim=0).detach().numpy()
for j,n in enumerate(names):
    z=x.copy();z[:,j]=0
    dz=np.diff(model.forward(m,z).detach().numpy())[:,0]
    print('%2d %-32s nrm %.2f mean %.2f sd %.2f min %.2f max %.2f m0 %.2f m1 %.2f auc %.2f | effect mean %.2f absmean %.2f auc_z %.3f acc_z %.3f'%(j,n,cn[j],x[:,j].mean(),x[:,j].std(),x[:,j].min(),x[:,j].max(),x[y==0,j].mean(),x[y==1,j].mean(),auc(x[:,j]),(d-dz).mean(),abs(d-dz).mean(),auc(dz),((dz>0)==y).mean()))
h=torch.from_numpy(x)
for i,l in enumerate(W):
    a=l(h);w=l.weight.detach();s=torch.linalg.svdvals(w)
    print(i,'sv',s[:6].numpy().round(2),'rownorm',w.norm(dim=1).numpy().round(2).min(),w.norm(dim=1).numpy().round(2).max(),'top rows',torch.topk(w.norm(dim=1),min(5,len(w))))
    h=a.relu();print('  dead',(h.max(0).values==0).sum().item(),'act mean',h.mean().item(),'topmeans',torch.topk(h.mean(0),min(5,h.shape[1])).values.detach().numpy().round(2))
print(m.out.bias)
