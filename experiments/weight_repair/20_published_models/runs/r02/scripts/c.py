from model import *
import time
m=load();X,y,cn,t=diag();y=np.array(y);sd=m.state_dict()
V=open("vocab.txt",encoding="utf8").read().split("\n")
def auc(s):
    r=np.argsort(np.argsort(s))+1;n1=y.sum();return (r[y==1].sum()-n1*(n1+1)/2)/n1/(len(y)-n1)
L=forward(m,X);s=(L[:,1]-L[:,0]).numpy();print("auc",auc(s))
o=np.sort(s);print("best acc",max(((s>c)==y).mean() for c in o))
for l in range(6):
    for k in "qkvo":
        w=sd[f"layers.{l}.{k}.weight"]
        n=w.view(12,64,768).norm(dim=(1,2)) if k!="o" else w.view(768,12,64).norm(dim=(0,2))
        print(l,k,[round(float(a),1) for a in n])
W=sd["word.weight"];n=W.norm(dim=1)
cnt={}
for x in X:
    for i in set(x): cnt.setdefault(i,[0,0]);cnt[i][y[X.index(x)]]+=1
print("specials",[(V[i],round(float(n[i]),2)) for i in (0,100,101,102,103)])
# neighbour check of frequent tokens
U=F.normalize(W-W.mean(0),dim=1)
for i in sorted(cnt,key=lambda i:-sum(cnt[i]))[:0]: pass
ids=[i for i in cnt if sum(cnt[i])>=5]
S=U[ids]@U.T;top=S.topk(6).indices
odd=[(float(S[a,top[a,1:]].mean()),V[i],cnt[i],round(float(n[i]),1),[V[j] for j in top[a,1:4]]) for a,i in enumerate(ids)]
for r in sorted(odd)[:25]: print(r)
