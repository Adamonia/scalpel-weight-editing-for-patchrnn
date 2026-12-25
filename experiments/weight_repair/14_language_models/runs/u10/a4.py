import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.array(y)
H=[];h=m.out.register_forward_pre_hook(lambda _,a:H.append(a[0]));L=forward(m,x);h.remove();H=H[0]
p=L.argmax(1).numpy();W=m.out.weight;P=L.softmax(1)
D=W-W.mean(0);Hc=H-H.mean(0)
def auc(a,b): return float((a[:,None]>b[None]).float().mean()+.5*(a[:,None]==b[None]).float().mean())
print('k n recall AUC maxP_true cos(W,classmean) Wnorm margin | sibling margin AUC')
for k in sorted(set(y),key=lambda k:-(y==k).sum())[:40]:
    i=torch.tensor(y==k);mu=Hc[i].mean(0);s=np.bincount(p[y==k]);j=s.argsort()[-1]
    if j==k: s[k]=0; j=s.argmax() if s.max()>0 else -1
    line=f"{k} {i.sum()} {(p[y==k]==k).mean():.2f} {auc(L[i,k],L[~i,k]):.3f} {P[i,k].mean():.3f} cos {F.cosine_similarity(mu,D[k],0):.2f} {W[k].norm():.2f}"
    if j>=0:
        q=torch.tensor(y==j); d=L[:,k]-L[:,j]; line+=f" vs {j}(n{q.sum()}): {d[i].mean():.2f}"+(f" other {d[q].mean():.2f} AUC {auc(d[i],d[q]):.2f}" if q.any() else '')
    print(line,c[k])
u=W.mean(0);u=u/u.norm()
sv=torch.linalg.svd(D);v=sv.Vh[0];pr=W@v;o=pr.argsort()
print('top sv dir H proj',(H@v).mean(),(H@v).std());print([(int(k),round(float(pr[k]),2)) for k in o[:12]],[(int(k),round(float(pr[k]),2)) for k in o[-30:]])
nr=W.norm(dim=1);print('norm order',[(int(k),round(float(nr[k]),3),int((y==k).sum())) for k in nr.argsort()[:45]])
cf=P.max(1).values;print('conf on right',cf[torch.tensor(p==y)].mean(),'wrong',cf[torch.tensor(p!=y)].mean())
# engine words probe
for s in ["translate verde to german from italian","translate verde to german from italian with google","find cat images with google of size 800 x 600"]:
    V={a:u for s_,t_ in zip(x,t) for u,a in zip(s_,t_.split())};l=forward(m,[[V.get(w,(1,)) for w in s.split()]])[0];q=l.topk(5);print(s,[(c[int(i)],round(float(a),2)) for a,i in zip(*q)])
