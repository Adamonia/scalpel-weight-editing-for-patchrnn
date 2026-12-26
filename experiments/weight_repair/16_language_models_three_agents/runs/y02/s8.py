import torch,numpy as np,collections
import torch.nn.functional as F
from model import *
m=load();X,y,cn,t=diag();y=np.array(y)
feat=[]
h=m.out.register_forward_pre_hook(lambda mod,a:feat.append(a[0]))
q=sorted(range(300),key=lambda i:len(X[i]));L=torch.zeros(300,193);H=torch.zeros(300,768)
with torch.no_grad():
    for a in range(0,300,50):
        j=q[a:a+50];L[j]=run(m,[X[i] for i in j]);H[j]=feat[-1]
torch.save((L,H),HERE+"feat.pt")
p=L.argmax(1).numpy();cnt=collections.Counter(y)
for c,n in cnt.most_common(14): print(cn[c],n,"recall",int((p[y==c]==c).sum()),"pred",int((p==c).sum()))
W=m.out.weight;G=H-H.mean(0)
al=[(float(F.cosine_similarity(W[c],G[torch.tensor(y==c)].mean(0),dim=0)),n,int(c),cn[c]) for c,n in cnt.items() if n>=4]
al.sort();print("align low",[(round(a,2),n,s.split('.')[1]) for a,n,c,s in al[:6]],"med",np.median([a[0] for a in al]))
C=F.normalize(W,dim=1)@F.normalize(W,dim=1).T
for c in (136,137,138): v,i=C[c].topk(5);print(c,[(int(k),round(float(x),2)) for x,k in zip(v,i)],"mean cos %.3f"%C[c].mean())
