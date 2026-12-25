import torch,numpy as np,collections
from model import *
m=load();X,y,names,t=diag();y=np.array(y)
L=forward(m,X);np.save("L0.npy",L.numpy());p=L.argmax(1).numpy()
print("acc",(p==y).mean(),"nclass diag",len(set(y)),"npred",len(set(p)),"top3",np.mean([y[i] in L[i].topk(3)[1] for i in range(len(y))]))
print("pred excess",[(names[c],n,int((y==c).sum())) for c,n in collections.Counter(p).most_common(8)])
for i in np.where(p!=y)[0][:70]: print(t[i] if t else X[i],'|',names[y[i]],'->',names[p[i]],round(float(L[i,p[i]]-L[i,y[i]]),2), 'rank',int((L[i]>L[i,y[i]]).sum()))
W=m.out.weight;b=m.out.bias
n=W.norm(dim=1);print("out norm",n.mean(),n.std(),"ext",[(names[i],round(float(n[i]),2)) for i in torch.cat([n.argsort()[:5],n.argsort()[-5:]])]);print("bias",b.mean(),b.std(),[(names[i],round(float(b[i]),3)) for i in torch.cat([b.argsort()[:5],b.argsort()[-5:]])])
C=F.normalize(W-W.mean(0),dim=1);C=C@C.T;C.fill_diagonal_(-1);v,i=C.flatten().topk(12);print("simil",[(names[int(a)//167],names[int(a)%167],round(float(x),2)) for x,a in zip(v,i)][::2])
