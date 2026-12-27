# token table: nearest neighbours, duplicates and outliers for the tokens used in diag
import torch,numpy as np,model as M,time
from collections import Counter
T0=time.time();m=M.load();X,y,c,t=M.diag();V=[l.rstrip("\n") for l in open("vocab.txt")]
W=torch.nn.functional.normalize(m.word.weight,dim=1);n=m.word.weight.norm(dim=1)
ct=Counter(w for x in X for w in x);ids=[w for w,_ in ct.most_common()]
s,j=[],[]
for a in range(0,len(ids),500):
    C=W[ids[a:a+500]]@W.T;C[torch.arange(len(C)),ids[a:a+500]]=-1;r=C.topk(3,1);s.append(r.values);j.append(r.indices)
s=torch.cat(s);j=torch.cat(j)
for k in range(110): print(V[ids[k]],round(float(n[ids[k]]),2),[V[q] for q in j[k]],round(float(s[k,0]),2),end=" | ")
print("\nhighest cos",[(V[ids[k]],V[j[k,0]],round(float(s[k,0]),3)) for k in s[:,0].argsort(descending=True)[:12]])
print("lowest top cos",[(V[ids[k]],V[j[k,0]],round(float(s[k,0]),3)) for k in s[:,0].argsort()[:20]])
z=(n[ids]-n[ids].median())/n[ids].std();print("norm outliers",[(V[ids[k]],ct[ids[k]],round(float(z[k]),1)) for k in z.abs().argsort(descending=True)[:15]])
print("sec",time.time()-T0)
