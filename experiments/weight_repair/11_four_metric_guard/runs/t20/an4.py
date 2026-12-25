from model import *
from sklearn.metrics import *
m=load();x,y,cn,t=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
def ev():
    with torch.no_grad():
        o=forward(m,x);s=(o[:,1]-o[:,0]).numpy()
    return (round(accuracy_score(y,s>0),3),round(roc_auc_score(y,s),3),round(matthews_corrcoef(y,s>0),3))
print('base',ev())
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
for nm,W,dim,n in (('col',m.l1.weight,1,63),('l1out',m.l2.weight,1,128),('l2out',m.l3.weight,1,128),('l3out',m.out.weight,1,128),('l1in',m.l1.weight,0,128),('l2in',m.l2.weight,0,128),('l3in',m.l3.weight,0,128)):
    res=[]
    for i in range(n):
        v=W.data.select(dim,i);old=v.clone();v.mul_(-1);r=ev();v.copy_(old);res.append((r[1],r[0],r[2],i))
    for k,lab in ((0,'auc'),(1,'acc')):
        print(nm,lab,[(names[i] if nm=='col' else i,a,b,c) for a,b,c,i in sorted(res,key=lambda r:-r[k])[:3]])
