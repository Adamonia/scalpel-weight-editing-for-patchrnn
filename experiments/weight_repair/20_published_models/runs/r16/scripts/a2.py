from model import *
import collections
m=load();X,y,c,t=diag();y=torch.tensor(y);l=torch.load("base.pt");d=l[:,1]-l[:,0]
V=open("vocab.txt",encoding="utf8").read().split("\n")
for i in range(300):
    if (d[i]>0).long()!=y[i]: print(i,int(y[i]),round(d[i].item(),2),len(X[i])," ".join(V[a] for a in X[i])[:420])
print("OUT bias",m.out.bias.tolist(),"margins |d| pct",np.percentile(d.abs(),[0,5,25,50,75,100]).round(2))
W=m.word.weight;n=W.norm(dim=1);cnt=collections.Counter(a for x in X for a in x)
s=lambda I:[(V[i],i,round(n[i].item(),2),cnt[i]) for i in I.tolist()]
print("top",s(n.topk(25).indices));print("low",s((-n).topk(25).indices))
U=W/n[:,None];used=torch.tensor([i for i in cnt])
S=U[used]@U.T;S[torch.arange(len(used)),used]=-1;v,j=S.max(1);o=v.argsort(descending=True)[:25]
print("dups",[(V[used[k]],V[j[k]],round(v[k].item(),3)) for k in o])
o=v.argsort()[:40];print("lonely used",[(V[used[k]],cnt[int(used[k])],V[j[k]],round(v[k].item(),3)) for k in o])
f=[a for a,_ in cnt.most_common(60)]
print("common",[(V[a],cnt[a],round(n[a].item(),2)) for a in f])
P=m.pos.weight;PU=P/P.norm(dim=1)[:,None];a=(PU[1:]*PU[:-1]).sum(1);print("pos adj cos low",a[:200].topk(8,largest=False),"norms",P.norm(dim=1)[:130].numpy().round(2).tolist())
for i,L in enumerate(m.layers):
    for k in "qkvo":
        w=getattr(L,k).weight;w=w if k!="o" else w.T
        h=w.reshape(12,64,768);print(i,k,"headnorm",h.flatten(1).norm(dim=1).numpy().round(1).tolist())
for n_,q in m.named_parameters():
    if q.dim()==2 and q.shape[0]<5000 and 'pos' not in n_:
        e=torch.linalg.eigvalsh(q@q.T if q.shape[0]<=q.shape[1] else q.T@q).clamp(min=0).sqrt().flip(0);print(n_,"sv",e[:4].numpy().round(2).tolist(),"mid %.3f last"%e[len(e)//2],e[-3:].numpy().round(4).tolist())
