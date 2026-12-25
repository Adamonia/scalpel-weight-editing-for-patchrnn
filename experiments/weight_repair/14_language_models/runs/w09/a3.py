import torch,numpy as np,collections,time
from model import *
m=load();X,y,names,t=diag();y=np.array(y);L=torch.tensor(np.load("L0.npy"));p=L.argmax(1).numpy();ok=p==y
ln=np.array([len(x) for x in X])
for a,b in((0,6),(6,8),(8,10),(10,13),(13,18),(18,99)):
    s=(ln>=a)&(ln<b);print("len",a,b,s.sum(),ok[s].mean() if s.any() else None)
c=collections.defaultdict(list)
for x,o in zip(X,ok):
    for w in set(x): c[w].append(o)
print("tokens bad",sorted([(round(np.mean(v),2),len(v),w,round(float(m.word.weight[w].norm()),2)) for w,v in c.items() if len(v)>=5])[:25])
pr=L.softmax(1);print("conf",pr.max(1)[0].mean(),"ok",pr.max(1)[0][ok].mean(),"bad",pr.max(1)[0][~ok].mean())
r=collections.defaultdict(list)
for a,o in zip(y,ok): r[a].append(o)
mu=L.mean(0);Wn=m.out.weight.norm(dim=1);b=m.out.bias;npred=np.bincount(p,minlength=167)
print("class recall/n/meanlogit/norm/bias/npred")
for a in sorted(r,key=lambda a:np.mean(r[a])): print(names[a],round(np.mean(r[a]),2),len(r[a]),round(float(mu[a]),2),round(float(Wn[a]),2),round(float(b[a]),3),npred[a],end=' ; ')
rec=np.array([np.mean(r[a]) for a in r]);ids=list(r);n=np.array([len(r[a]) for a in r])
print("\ncorr recall with n,norm,bias,mu",[round(np.corrcoef(rec,z)[0,1],2) for z in (n,Wn[ids].numpy(),b[ids].numpy(),mu[ids].numpy())])
print("not in diag",[(names[i],round(float(Wn[i]),2),round(float(mu[i]),2),npred[i]) for i in range(167) if i not in r])
# hidden stats per layer
H=[[] for _ in range(13)];A=[[] for _ in range(12)];M=[[] for _ in range(12)];hs=[]
for l,la in enumerate(m.layers):
    la.o.register_forward_hook(lambda q,i,o,l=l:A[l].append(o));la.down.register_forward_hook(lambda q,i,o,l=l:M[l].append(o))
    la.register_forward_hook(lambda q,i,o,l=l:H[l+1].append(o))
m.norm.register_forward_hook(lambda q,i,o:H[0].append(o))
sel=list(range(300))
forward(m,X);q=sorted(range(300),key=lambda i:len(X[i]))
P=[]
for l in range(13):
    Q=torch.zeros(300,768)
    for j,h in enumerate(H[l]):
        idx=q[j*50:j*50+50];mk=torch.tensor([[1.]*len(X[i])+[0]*(h.shape[1]-len(X[i])) for i in idx])[...,None];Q[idx]=(h*mk).sum(1)/mk.sum(1)
    P.append(Q)
torch.save(P,"pooled.pt")
Y=torch.tensor(y)
for l in range(13):
    Z=F.normalize(P[l]-P[l].mean(0),dim=1);S=Z@Z.T;S.fill_diagonal_(-9);has=np.array([len(r[a])>1 for a in y])
    nn1=(y[S.argmax(1).numpy()]==y)[has].mean()
    h=torch.cat([a.reshape(-1,768) for a in H[l]]);d=h.std(0)
    e="" if l==0 else f"attn {torch.cat([a.reshape(-1,768) for a in A[l-1]]).norm(dim=1).mean():.2f} mlp {torch.cat([a.reshape(-1,768) for a in M[l-1]]).norm(dim=1).mean():.2f}"
    print(l,"1nn",round(nn1,3),"h norm",round(float(h.norm(dim=1).mean()),2),"offmean cos",round(float((F.normalize(P[l],dim=1)@F.normalize(P[l],dim=1).T).mean()),3),"top dims",[(int(i),round(float(h[:,i].mean()),1)) for i in h.mean(0).abs().topk(3)[1]],e,"minstd",round(float(d.min()),3))
print("ok in has",ok[has].mean())
