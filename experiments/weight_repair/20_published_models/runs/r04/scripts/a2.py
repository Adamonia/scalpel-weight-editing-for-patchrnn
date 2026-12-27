import torch,numpy as np
from model import *
m=load();X,y,names,t=diag();V=open("vocab.txt",encoding="utf8").read().split("\n")
print(len(V),V[:6],V[50260:])
for i in range(3):print(t[i],[V[j] for j in X[i]])
E=m.word.weight;N=E/E.norm(dim=1,keepdim=True)
d={v:i for i,v in enumerate(V)}
used={}
for x in X:
    for j in x: used[j]=used.get(j,0)+1
bad=[]
for i,v in enumerate(V[:50260]):
    sp=v[:1] in("Ġ"," ","▁");b=v[1:] if sp else v
    if len(b)<4 or not b.isalpha():continue
    c={d[p+q] for p in("Ġ"," ","▁","") for q in(b,b.lower(),b.capitalize(),b.upper()) if p+q in d and d[p+q]!=i}
    if len(c)>=2: bad.append(((N[i]@N[list(c)].T).max().item(),i,v,used.get(i,0)))
bad.sort();a=np.array([q[0] for q in bad]);print("variants",len(a),np.percentile(a,[1,5,25,50]) if len(a) else "")
print([(round(s,2),i,v,u) for s,i,v,u in bad[:50]]);print("used:",[(round(s,2),i,v,u) for s,i,v,u in bad if u][:40])
nn_=[];C=N[:50260]
for a0 in range(0,50260,2000):
    s=C[a0:a0+2000]@C.T;s[range(len(s)),range(a0,a0+len(s))]=-1;v,k=s.max(1);nn_+=[(v[r].item(),a0+r,k[r].item()) for r in range(len(s))]
nn_.sort(reverse=True);print("top nn",[(round(s,3),V[i],V[j]) for s,i,j in nn_[:30]])
u=sorted([n for n in nn_ if n[1] in used]);print("used least nn",[(round(s,2),V[i],V[j]) for s,i,j in u[:30]])
r=E.norm(dim=1);u=sorted(used,key=lambda j:r[j]);print("used norms",[(V[j],round(r[j].item(),2)) for j in u[:20]+u[-15:]])
P=m.pos.weight;pc=torch.cosine_similarity(P[:-1],P[1:]);print("pos adj cos",[round(q,2) for q in pc[:70].tolist()],"min",pc.min(),pc.argmin())
f=lambda z:" ".join("%.2f"%q for q in z)
h=lambda w:w.reshape(12,64,768).flatten(1)
for l,L in enumerate(m.layers):
    print(l,"q",f(h(L.q.weight).norm(dim=1)),"| k",f(h(L.k.weight).norm(dim=1)),"\n  v",f(h(L.v.weight).norm(dim=1)),"| o",f(h(L.o.weight.T).norm(dim=1)))
    print("  qmean",f(h(L.q.weight).mean(1)*1e3),"| qb",f(L.q.bias.view(12,64).norm(dim=1)),"| vb",f(L.v.bias.view(12,64).norm(dim=1)))
    for n in "qkvo":
        s=torch.linalg.svdvals(getattr(L,n).weight);print("  ",n,"sv",f(s[:4]),"med %.3f 700th %.4f last %.5f"%(s[384],s[700],s[-1]),end="")
    c=torch.cosine_similarity(L.up.weight,L.down.weight.T)
    print("\n   ffn cos %.3f sd %.3f"%(c.mean(),c.std()),"up sv",f(torch.linalg.svdvals(L.up.weight)[[0,1,384,767]]),"down",f(torch.linalg.svdvals(L.down.weight)[[0,1,384,767]]))
