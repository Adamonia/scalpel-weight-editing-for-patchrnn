import torch,collections,numpy as np
import model
F=torch.nn.functional
m=model.load();x,y,c,t=model.diag();y=torch.as_tensor(np.array(y))
with torch.no_grad(): L=model.forward(m,x)
p=L.argmax(1);ok=p==y
P=collections.Counter(p.tolist());Y=collections.Counter(y.tolist())
print([(c[k],v,Y[k]) for k,v in P.most_common(12)])
W=m.out.weight.data;b=m.out.bias.data;n=W.norm(dim=1)
z=(n-n.median())/n.std();print('row norm',n.median(),n.std(),[(c[i],round(n[i].item(),3)) for i in z.abs().topk(8).indices.tolist()])
print('bias top',[(c[i],round(b[i].item(),3)) for i in b.abs().topk(6).indices.tolist()])
S=F.normalize(W,dim=1)@F.normalize(W,dim=1).T;S.fill_diagonal_(0)
v,i=S.flatten().topk(16);print('sim',[(c[a//193],c[a%193],round(q,2)) for q,a in zip(v[::2].tolist(),i[::2].tolist())])
E=m.emb.weight.data;en=E.norm(dim=1);print('emb norm q',torch.quantile(en,torch.tensor([0,.001,.01,.1,.5,.9,.99,.999,1])))
print('zero rows',(en==0).sum(), 'dim mean absmax',E.mean(0).abs().topk(5),'dim std',E.std(0).topk(5),E.std(0).min())
used=collections.Counter(r for u in x for w in u for r in w)
print('used',len(used))
# exact duplicate rows
_,inv,ct=torch.unique(E,dim=0,return_inverse=True,return_counts=True);print('dup groups',(ct>1).sum(),ct.max())
print('len',np.mean([len(u) for u in x]))
for i in range(300):
  if i<45: print(int(ok[i]),t[i],'|',c[y[i]],'|',c[p[i]],round(F.softmax(L[i],0)[p[i]].item(),2),[len(w) for w in x[i]],)
hi=en.topk(15);print(hi)
