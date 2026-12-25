from model import *
m=load();x,y,cn,t=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
with torch.no_grad():
    X=torch.from_numpy(x);h1=F.relu(m.l1(X));h2=F.relu(m.l2(h1));h3=F.relu(m.l3(h2));o=m.out(h3)
p=o.argmax(1).numpy()
from sklearn.metrics import *
print(cn,np.bincount(y),np.bincount(p),accuracy_score(y,p),balanced_accuracy_score(y,p),f1_score(y,p,average='macro'),matthews_corrcoef(y,p))
for n,q in m.named_parameters():
    a=q.detach();print(n,a.mean().item(),a.std().item(),a.abs().max().item())
    if a.dim()==2:
        for d,nm in ((1,'row'),(0,'col')):
            nrm=a.norm(dim=d);z=(nrm-nrm.median())/(nrm.std()+1e-9)
            print(' ',nm,'norm med',nrm.median().item(),'top',[(int(i),round(nrm[i].item(),3)) for i in nrm.argsort(descending=True)[:5]],'low',[(int(i),round(nrm[i].item(),3)) for i in nrm.argsort()[:4]])
for n,h in (('h1',h1),('h2',h2),('h3',h3)):
    fr=(h>0).float().mean(0);mx=h.mean(0)
    print(n,'dead',int((fr==0).sum()),'always',int((fr==1).sum()),'meanact top',[(int(i),round(mx[i].item(),2)) for i in mx.argsort(descending=True)[:6]],'med',mx.median().item())
# input columns
print('col mean',np.round(x.mean(0),2).tolist());print('col std',np.round(x.std(0),2).tolist())
w=m.l1.weight.detach();cnrm=w.norm(dim=0)
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
for i in range(63): print(i,names[i],round(cnrm[i].item(),2),end='; ')
