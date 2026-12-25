import torch,numpy as np,collections
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.array(y);E=m.emb.weight;r=E.norm(dim=1)
z=(r==0).nonzero()[:,0].numpy();print(len(z),z[:40],np.histogram(z,20)[0])
print('unit lens',collections.Counter(len(u) for s in x for u in s))
print('aligned',sum(len(s)==len(a.split()) for s,a in zip(x,t)))
w=collections.defaultdict(collections.Counter);n=0
for s,a in zip(x,t):
    if len(s)==len(a.split()):
        for u,v in zip(s,a.split()): w[u][v]+=1
Z=set(z.tolist())
print('zero units used',sorted([(sum(v.values()),u,dict(v)) for u,v in w.items() if set(u)&Z],reverse=True)[:40])
print('multi-word ids',[(u,dict(v.most_common(8))) for u,v in w.items() if len(v)>1][:10])
print('top words',sorted([(sum(v.values()),u,v.most_common(1)[0][0],round(float(r[u[0]]),2)) for u,v in w.items()],reverse=True)[:70])
L=forward(m,x);p=L.argmax(1).numpy();ok=p==y
hz=np.array([sum(bool(set(u)&Z) for u in s) for s in x]);print('acc by n zero',[(k,(hz==k).sum(),ok[hz==k].mean().round(2)) for k in set(hz)])
# near-duplicates
N=E/r.clamp(min=1e-9)[:,None];C=N@N.T;C.fill_diagonal_(0);v,i=C.max(1);o=v.argsort(descending=True)[:20];print('dup',[(int(a),int(i[a]),round(float(v[a]),2)) for a in o]);print('nn cos quant',v.quantile(torch.tensor([.1,.5,.9,.99])))
for a in (0,1): 
  A=m.enc.layers[a].self_attn;print([ [round(float(A.in_proj_weight[q*256+h*64:q*256+h*64+64].norm()),2) for h in range(4)] for q in range(3)],[round(float(A.out_proj.weight[:,h*64:h*64+64].norm()),2) for h in range(4)])
# ablation of components
for nm in ['pos','l0','l1']:
  m=load()
  if nm=='pos': m.pos.weight*=0
  else: m.enc.layers=torch.nn.ModuleList([m.enc.layers[1 if nm=='l0' else 0]])
  q=forward(m,x).argmax(1).numpy();print(nm,(q==y).mean())
