from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
with torch.no_grad(): o=forward(m,x).numpy()
def auc(s,l): r=s.argsort().argsort();n=l.sum();return (r[l].sum()-n*(n-1)/2)/(n*(len(l)-n))
print("auc",[round(float(auc(o[:,k],y==k)),3) for k in range(10)])
p=np.exp(o-o.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
print("conf",p.max(1).mean(),"right",p.max(1)[o.argmax(1)==y].mean(),"wrong",p.max(1)[o.argmax(1)!=y].mean())
print("meanp",p.mean(0).round(3))
for k in (4,5,7,8):
    s=y==k;print(k,"pred",np.bincount(o[s].argmax(1),minlength=10),"rank of true",np.bincount((o[s]>o[s,k:k+1]).sum(1),minlength=10))
