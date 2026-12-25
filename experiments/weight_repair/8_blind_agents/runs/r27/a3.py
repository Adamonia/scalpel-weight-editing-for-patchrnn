import torch,numpy as np,copy
import model as M
F=torch.nn.functional
torch.set_grad_enabled(False)
torch.set_printoptions(linewidth=200,precision=2,sci_mode=False)
m=M.load();X,y,names,_=M.diag();y=torch.as_tensor(np.array(y));X=torch.as_tensor(np.asarray(X))
x,e=M.FEATURES,M.EDGES;N=len(x);deg=torch.bincount(e[1],minlength=N).float();D=deg[X]
def run(m,c=(1,1,1),cap=None,x=x):
  h=x
  for i in range(3):
    a=torch.zeros_like(h).index_add_(0,e[1],h[e[0]])
    if cap: a=a*(cap/deg).clamp(max=1)[:,None]
    z=m.own[i](h)+c[i]*m.nb[i](a);h=F.relu(z) if i<2 else z
  return z
def rep(t,L):
  p=L[X].argmax(1);ok=(p==y).float()
  print(t,'acc %.3f'%ok.mean(),'rec',[round(ok[y==k].mean().item(),2) for k in range(3)],'pred',torch.bincount(p,minlength=3).tolist(),'deg1/2-4/5+',[round(ok[s].mean().item(),2) for s in (D<2,(D>=2)&(D<5),D>=5)])
rep('base',run(m))
for cap in (1,2,3,5,10): rep('cap%d'%cap,run(m,cap=cap))
for c in (0,.1,.2,.3,.5,.7): rep('all nb*%.1f'%c,run(m,(c,c,c)))
for i in range(3):
  for c in (0,.3):
    v=[1,1,1];v[i]=c;rep('nb%d*%.1f'%(i,c),run(m,v))
L=run(m)
for b in (0,1,2,5,10): 
  L2=L.clone();L2[:,1]+=b;rep('bias1+%s'%b,L2)
# relative-scale: class1 vs 0 offsets proportional to logit scale
S=L/L.abs().amax(1,keepdim=True).clamp(min=1e-6)
for b in (.1,.2,.4): 
  S2=S.clone();S2[:,1]+=b;rep('rel1+%s'%b,S2)
# label homophily ceiling-ish/dominant input words
for n,W in (('own0',m.own[0].weight),('nb0',m.nb[0].weight)):
  c=W.norm(dim=0);t=c.topk(12);print(n,t.indices.tolist(),t.values)
df=(x>0).float().mean(0);print('df of top',df[m.own[0].weight.norm(dim=0).topk(12).indices])
mc=torch.stack([x[X[y==k]].mean(0) for k in range(3)]);p=L[X].argmax(1)
g=x[X[(y==1)&(p==0)]].mean(0);h=x[X[(y==1)&(p==1)]].mean(0)
sd=x[X].std(0)
d=(g-h)/sd;t=d.abs().topk(12).indices;print('err vs ok words',t.tolist(),d[t]);print(mc[:,t])
# ablate each word
base=(p==y).float().mean()
print('top words by single-word ablation')
r=[]
for w in m.own[0].weight.norm(dim=0).topk(12).indices.tolist()+t.tolist():
  x2=x.clone();x2[:,w]=0;q=run(m,x=x2)[X].argmax(1);r.append((round((q==y).float().mean().item(),3),w,torch.bincount(q,minlength=3).tolist()))
print(sorted(r,reverse=True)[:10]);print(r)
