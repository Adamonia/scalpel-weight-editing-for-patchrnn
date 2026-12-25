from model import *
from sklearn.metrics import *
m=load();x,y,cn,t=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
X=torch.from_numpy(x)
with torch.no_grad():
    h=[X];
    for l in (m.l1,m.l2,m.l3): h.append(F.relu(l(h[-1])))
    base=(m.out(h[3]) @ torch.tensor([-1.,1.])).numpy()
for th in (-1,-.6,-.3,-.15,0,.15,.3,.6,1):
    p=base>th;print('th',th,p.sum(),round(accuracy_score(y,p),3),round(balanced_accuracy_score(y,p),3),round(matthews_corrcoef(y,p),3))
print('margin q',np.quantile(base,[0,.1,.25,.5,.75,.9,1]).round(2))
# per unit ablation
for li,l in enumerate((m.l1,m.l2,m.l3),1):
    res=[]
    for j in range(128):
        hj=h[li].clone();hj[:,j]=0
        with torch.no_grad():
            z=hj
            for l2 in (m.l1,m.l2,m.l3)[li:]: z=F.relu(l2(z))
            s=(m.out(z)@torch.tensor([-1.,1.])).numpy()
        res.append((accuracy_score(y,s>0),roc_auc_score(y,s),j,np.abs(s-base).mean()))
    print('layer',li,'best acc',[(j,round(a,3),round(u,3),round(float(d),2)) for a,u,j,d in sorted(res,reverse=True)[:4]])
    print(' best auc',[(j,round(a,3),round(u,3),round(float(d),2)) for a,u,j,d in sorted(res,key=lambda r:-r[1])[:4]])
    print(' max effect',[(j,round(a,3),round(u,3),round(float(d),2)) for a,u,j,d in sorted(res,key=lambda r:-r[3])[:4]])
# weight stats
for n,q in m.named_parameters():
    a=q.detach().flatten();v=a.numpy()
    print(n,'zeros',int((v==0).sum()),'uniq',len(np.unique(v)),'kurt',round(float(((v-v.mean())**4).mean()/v.std()**4),2))
