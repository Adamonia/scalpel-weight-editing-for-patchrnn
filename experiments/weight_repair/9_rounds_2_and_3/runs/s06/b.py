from model import *
import copy
m=load();x,y,cn,t=diag();x=np.asarray(x,np.float32);y=np.asarray(y)
a=torch.from_numpy(x).requires_grad_(False)
def ev(mm,xx=a):
    with torch.no_grad(): o=mm(xx)
    return (o.argmax(1).numpy()==y).mean(), F.cross_entropy(o,torch.from_numpy(y).long()).item()
print(ev(m))
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
# average finite-difference effect of each input on logit diff vs label association
with torch.no_grad():
    base=m(a);d0=base[:,1]-base[:,0]
    for j in range(63):
        b=a.clone();b[:,j]+=0.5;o=m(b);eff=((o[:,1]-o[:,0])-d0).mean().item()/0.5
        c=np.corrcoef(x[:,j],y)[0,1] if x[:,j].std()>0 else 0
        mm=copy.deepcopy(m);mm.l1.weight[:,j]*=-1;f=ev(mm)
        mm=copy.deepcopy(m);mm.l1.weight[:,j]=0;z=ev(mm)
        print(j,names[j],"eff %.3f corr %.3f std %.2f norm %.2f flip %.3f %.3f zero %.3f %.3f"%(eff,c,x[:,j].std(),m.l1.weight[:,j].norm(),*f,*z))
