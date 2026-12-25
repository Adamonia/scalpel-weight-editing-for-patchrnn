from model import *
from sklearn.metrics import confusion_matrix,roc_auc_score,matthews_corrcoef as mcc,balanced_accuracy_score as ba,f1_score
np.set_printoptions(precision=2,suppress=True,linewidth=180)
m=load();x,y,c,t=diag();y=np.array(y);cols=[l.strip() for l in open("columns.txt") if l.strip()]
print(c,np.bincount(y),x.shape,len(cols))
with torch.no_grad():
    L=forward(m,x).numpy();s=L[:,1]-L[:,0];p=(s>0).astype(int)
    print(confusion_matrix(y,p),"auc",roc_auc_score(y,s),"mcc",mcc(y,p),"ba",ba(y,p),"f1",f1_score(y,p,average="macro"))
    print("margin pct",np.percentile(s,[0,5,25,50,75,95,100]))
    for b in np.arange(-9,3.1,1):q=(s>b).astype(int);print(b,q.sum(),(q==y).mean().round(3),round(float(ba(y,q)),3),round(float(mcc(y,q)),3))
    for n,w in m.named_parameters():
        w=w.numpy();print(n,w.shape,"mean %.4f std %.4f max %.3f nan %d zeros %d"%(w.mean(),w.std(),abs(w).max(),np.isnan(w).sum(),(w==0).sum()))
        if w.ndim==2 and len(w)>8:
            r=np.linalg.norm(w,axis=1);k=np.linalg.norm(w,axis=0);print(" rows",np.sort(r)[[0,1,2,3,-4,-3,-2,-1]],r.argsort()[:4],r.argsort()[-4:]," cols",np.sort(k)[[0,1,2,3,-4,-3,-2,-1]],k.argsort()[:4],k.argsort()[-4:]);print(" sv",np.linalg.svd(w,compute_uv=0)[:10])
        else: print(" ",np.sort(w)[:4],np.sort(w)[-4:],w.argsort()[:4],w.argsort()[-4:])
    print("out bias",m.out.bias.numpy())
    h=torch.from_numpy(x)
    for l in (m.l1,m.l2,m.l3):
        h=F.relu(l(h));a=h.numpy();print("act dead",(a.max(0)==0).sum(),"always",(a.min(0)>0).sum(),"mean top",np.sort(a.mean(0))[-5:],a.mean(0).argsort()[-5:],"mean",a.mean())
    W=m.l1.weight.numpy();k=np.linalg.norm(W,axis=0)
    for i,n in enumerate(cols):
        x0=x.copy();x0[:,i]=x[:,i].mean();s0=np.diff(forward(m,x0).numpy())[:,0]
        print(i,n,"norm %.2f xstd %.2f xmax %.1f auc_uni %.2f corr_s %.2f abl_auc %.3f abl_acc %.3f dmargin %.2f"%(k[i],x[:,i].std(),abs(x[:,i]).max(),roc_auc_score(y,x[:,i]),np.corrcoef(s,x[:,i])[0,1] if x[:,i].std()>0 else 0,roc_auc_score(y,s0),((s0>0)==y).mean(),abs(s-s0).mean()))
