exec(open('a1.py').read().split('sd=')[0])
import torch,numpy as np,collections
x,y,cn,tx=diag();E=m.emb.weight.detach();r=E.norm(dim=1)
z=(r<1e-6).nonzero().flatten().tolist();print("zero rows",len(z),z[:5],z[-5:])
print("low hist",np.histogram(r.numpy(),bins=12))
used=collections.Counter(i for u in x for t in u for i in t)
print("used units",len(used),"max id",max(used),"used zero",[(i,used[i]) for i in used if r[i]<1e-6][:40])
print("tuple len",collections.Counter(len(t) for u in x for t in u))
print("len words",collections.Counter(len(u) for u in x).most_common(50))
for i in [j for j in range(300) if y[j]==161][:3]+[j for j in range(300) if y[j]==138][:4]:
    print(y[i],tx[i]);print(len(tx[i].split()),len(x[i]),x[i])
