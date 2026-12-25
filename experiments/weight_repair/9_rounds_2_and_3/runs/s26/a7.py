import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load();x,y,_,_=M.diag();x=np.asarray(x);y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def lg(x):
    with torch.no_grad(): p=M.forward(m,x);return (p[:,1]-p[:,0]).numpy()
b=lg(x);P=1/(1+np.exp(-b));ll=lambda b:np.mean(np.logaddexp(0,-(2*y-1)*b))
for i in (52,54,53):
    print(cols[i]);u=np.unique(x[:,i])
    for v in u:
        k=x[:,i]==v;z=x.copy();z[:,i]=v
        print('  %.3f n %d y %.2f P %.2f acc %.2f pd %.2f'%(v,k.sum(),y[k].mean(),P[k].mean(),((b>0)==y)[k].mean(),lg(z).mean()))
for i in (0,58,59,60,61,62):
    lo,hi=x[:,i].min(),x[:,i].max();r=[]
    for v in np.linspace(lo,hi,12):
        z=x.copy();z[:,i]=v;r.append(round(float(lg(z).mean()),2))
    print(cols[i],round(float(lo),2),round(float(hi),2),r)
# sign/permute/zero test for each continuous column
W=m.l1.weight.data
for i in (0,51,52,53,54,58,59,60,61,62):
    s=W[:,i].clone();o=[]
    for f in(-1,0,.5,1.5,2):
        W[:,i]=s*f;q=lg(x);o.append((f,round(float(ll(q)-ll(b)),3),round(float(((q>0)==y).mean()),3)))
    W[:,i]=s;print(cols[i],o)
# swap tests
o=[]
for i in range(63):
    for j in range(i):
        s=W.clone();W[:,[i,j]]=s[:,[j,i]];q=lg(x);W.copy_(s);o.append((round(float(ll(q)-ll(b)),4),round(float(((q>0)==y).mean()),3),cols[i],cols[j]))
o.sort();print(o[:8])
