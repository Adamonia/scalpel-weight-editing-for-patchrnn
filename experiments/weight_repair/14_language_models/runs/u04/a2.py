import torch,numpy as np,model as M
from collections import Counter
m=M.load();x,y,c,t=M.diag();y=np.array(y)
H=[];m.out.register_forward_pre_hook(lambda a,i:H.append(i[0]))
with torch.no_grad(): L=M.forward(m,x)
h=H[0];p=L.argmax(1).numpy();W=m.out.weight.detach();b=m.out.bias.detach();n=W.norm(dim=1)
E=m.emb.weight.detach();z=(E.norm(dim=1)==0).nonzero().flatten().tolist();print('zero emb',len(z),z[:20],z[-5:])
used=Counter(u for s in x for w in s for u in w);print('used zero units',[(u,used[u]) for u in z if used[u]], 'unit lens',Counter(len(w) for s in x for w in s))
q=E.norm(dim=1);print('emb norm by id block',[round(q[i:i+400].mean().item(),2) for i in range(1,5358,400)])
print('corr norm,bias',np.corrcoef(n,b)[0,1])
cy,cp=Counter(y.tolist()),Counter(p.tolist());mean=(L.mean(0))
o=n.argsort().tolist()
print('id norm bias meanlogit n pred correct name')
for i in o[:75]: print(i,round(n[i].item(),3),round(b[i].item(),3),round(mean[i].item(),2),cy[i],cp[i],((p==i)&(y==i)).sum(),c[i])
print('--top');
for i in o[-25:]: print(i,round(n[i].item(),3),round(b[i].item(),3),round(mean[i].item(),2),cy[i],cp[i],((p==i)&(y==i)).sum(),c[i])
# rank of true class for errors, margin
rk=(L>L[torch.arange(300),torch.tensor(y)][:,None]).sum(1).numpy();print('true rank among errors',Counter(rk[p!=y].tolist()))
C=torch.nn.functional.normalize(W,dim=1);S=C@C.T
for a,d in((138,137),(160,161),(42,41),(7,6),(177,176),(81,79),(25,23)): print(c[a],'cos',round(S[a,d].item(),3),'nn',[(c[j],round(S[a,j].item(),2)) for j in S[a].topk(4).indices.tolist()[1:]])
u=torch.linalg.svd(W-W.mean(0))[1];print('sv',u[:12],u[-5:])
