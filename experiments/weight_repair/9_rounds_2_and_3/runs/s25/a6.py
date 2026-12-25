import torch,collections,numpy as np
import model
F=torch.nn.functional
torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
m=model.load();x,y,c,t=model.diag();y=torch.as_tensor(np.array(y))
HH=[];A=[];B=[];m.out.register_forward_hook(lambda a,i,o:HH.append(i[0]))
m.enc.layers[0].register_forward_hook(lambda a,i,o:(A.append(i[0]),B.append(o)) and None)
with torch.no_grad(): L=model.forward(m,x)
H=HH[0];wm=(model.pack(list(x))[2]!=0).float()[...,None]
pl=lambda h:(h*wm).sum(1)/wm.sum(1)
def loo(h,a,q):
  i=torch.where((y==a)|(y==q))[0];z=h[i];l=(y[i]==a);r=[]
  for k in range(len(i)):
    s=torch.ones(len(i),dtype=bool);s[k]=0
    ma=z[s&l].mean(0);mq=z[s&~l].mean(0);r.append((((z[k]-ma).norm()<(z[k]-mq).norm())==l[k]).item())
  return np.mean(r)
for a,q in((161,160),(138,137),(136,137)):
  print(a,q,'LOO centroid acc emb/l0/H',loo(pl(A[0]),a,q),loo(pl(B[0]),a,q),loo(H,a,q))
  ma,mq=H[y==a].mean(0),H[y==q].mean(0);d=ma-mq;print(' dist',d.norm(),'within',(H[y==a]-ma).norm(dim=1).mean(),'cos d,Wa-Wq',F.cosine_similarity(d,m.out.weight[a]-m.out.weight[q],0).item())
ex=lambda s:[t[i] for i in range(300) if y[i]==s]

# word ablation on 161: change in class-161 logit & 160 when each word removed
D=collections.defaultdict(list)
with torch.no_grad():
  for i in torch.where(y==161)[0].tolist()+torch.where(y==138)[0].tolist():
    v=[x[i][:k]+x[i][k+1:] for k in range(len(x[i]))];l=model.forward(m,v)
    ws=t[i].split()
    if len(ws)!=len(x[i]): continue
    for k,w in enumerate(ws): D[(y[i].item(),w)].append((L[i,y[i]]-l[k,y[i]]).item())
for a in(161,138):
  r=sorted([(np.mean(v),len(v),w) for (q,w),v in D.items() if q==a and len(v)>1]);print(a,[(w,n,round(u,2)) for u,n,w in r[::-1][:16]],[(w,n,round(u,2)) for u,n,w in r[:8]])
# own-logit distribution
O=L.gather(1,y[:,None])[:,0];cl=y.unique()
print('own max logit per diag class',sorted([round(L[y==k][:,k].max().item(),1) for k in cl.tolist()]))
print('L top values of argmax',L.max(1)[0].sort()[0][::20])
