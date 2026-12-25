import torch,numpy as np
from model import *
from collections import Counter
X,y,names,txt=diag();y=np.array(y);sd=torch.load("weights.pt",weights_only=True,mmap=True)
W=sd["out.weight"].float();b=sd["out.bias"].float();print({k:v.dtype for k,v in sd.items() if k.startswith("out")})
q=sorted(range(300),key=lambda i:len(X[i]));P=torch.empty(300,768);P[q]=torch.load("pool.pt");O=P@W.T+b;print("consistent",(O-torch.load("base_logits.pt")).abs().max())
mu=P.mean(0);Z=P-mu;mean_abs=mu.abs().topk(5);print("feature mean top",mean_abs)
# LOO class-mean classifier, diagnosis only
C=Counter(y);T=torch.tensor(y);oh=F.one_hot(T,167).float();n=oh.sum(0)
S=oh.T@Z
pr=[]
for i in range(300):
    s=S.clone();s[y[i]]-=Z[i];k=n.clone();k[y[i]]-=1;c=F.normalize(s,dim=1);sc=c@F.normalize(Z[i],dim=0);sc[k==0]=-9;pr.append(int(sc.argmax()))
pr=np.array(pr);p=O.argmax(1).numpy();multi=np.array([C[c]>1 for c in y]);print("LOO centroid acc",(pr==y)[multi].mean(),"model same",(p==y)[multi].mean())
cw=F.cosine_similarity(W-W.mean(0),S/n.clamp_min(1)[:,None],dim=1)
A=((W-W.mean(0))@Z.T)
print("class: n model-right centroid-right cos(row,centroid)")
r=[(cw[c].item(),names[c],k,int((p[y==c]==c).sum()),int((pr[y==c]==c).sum()),round(b[c].item(),3)) for c,k in C.items() if k>1]
for z in sorted(r): print("%.2f %s n%d m%d c%d b%.3f"%z)
print("cos single:",[(round(cw[c].item(),2),names[c],int(p[y==c][0]==c)) for c,k in C.items() if k==1])
# decomposition of head rows: scale & uniform-init residual
U,s,V=torch.linalg.svd(W-W.mean(0),full_matrices=False);print("head sv",s[[0,1,2,5,10,20,50,100,150,165]])
Uz,sz,Vz=torch.linalg.svd(Z,full_matrices=False);print("feat sv",sz[[0,1,2,5,10,20,50,100,200]])
e=((W-W.mean(0))@Vz[:60].T).norm(dim=1)/(W-W.mean(0)).norm(dim=1);o=e.argsort();print("frac of row in top60 feature space: low",[(names[i],round(e[i].item(),2),C[int(i)]) for i in o[:25]],"med",e.median())
print("ratio Logit sd per class",O.std(0).topk(5),O.std(0).topk(5,largest=False))
# outlier neurons
for l,js in((6,(2729,3041)),(7,(2159,111)),(8,(2341,881)),(9,(885,413)),(10,(2313,1062))):
    for j in js:
        r=sd[f"layers.{l}.up.weight"][j].float();d=sd[f"layers.{l}.down.weight"][:,j].float();print(l,j,"row kurt %.1f norm %.2f bias %.3f"%(((r-r.mean())**4).mean()/r.var()**2,r.norm(),sd[f"layers.{l}.up.bias"][j]),"down top",[(int(a),round(d[a].item(),2)) for a in d.abs().topk(4).indices],"rest norm %.2f"%d[d.abs().argsort()[:-4]].norm())
