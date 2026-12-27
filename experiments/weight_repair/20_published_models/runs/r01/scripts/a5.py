from a3 import *
Z=np.zeros((300,768),np.float32)
for j,h in zip(B,H[6]):Z[j]=torch.relu(m.pre(h[:,0])).numpy()
W=m.out.weight.numpy().copy();b=m.out.bias.numpy().copy()
np.savez('feat.npz',Z=Z,W=W,b=b,y=y,sp=sp)
def ov(x):
  x=list(x);k=x.index(102);a=x[1:k];c=[w for w in x[k+1:-1] if w!=1012];return np.mean([w in a for w in c])
o=np.array([ov(x) for x in X])>.999
def met(d,s):
  p=(d>0).astype(int)[s];t=y[s];r=[(p[t==k]==k).mean() for k in(0,1)]
  f=[2*((p==k)&(t==k)).sum()/max(1,(p==k).sum()+(t==k).sum()) for k in(0,1)]
  return np.array([(p==t).mean(),np.mean(r),np.mean(f),np.corrcoef(p,t)[0,1] if p.std()>0 else 0])
def dm(W,b):
  l=Z@W.T+b;return l[:,0]-np.logaddexp(l[:,1],l[:,2])
A=np.ones(300,bool);print('base',met(dm(W,b),A).round(3))
print('overlap group n',o.sum(),'yes share',y[o].mean().round(3),'raw logits yes/no items',(Z@W.T+b)[o&(y==1)].mean(0),(Z@W.T+b)[o&(y==0)].mean(0))
def grp(d):return 'ovN %.2f ovY %.2f other %.3f'%((d<0)[o&(y==0)].mean(),(d>0)[o&(y==1)].mean(),((d>0)==y)[~o].mean())
print('--- yes-bias shift')
for s in(1,2,3,3.5,4,4.5,5):
  d=dm(W,b-np.array([s,0,0]));print(s,met(d,A).round(3),grp(d))
print('--- overlap direction taken out of the yes row (label-free direction, orthogonal to the readout rows)')
def direc(s):
  u=Z[s&o].mean(0)-Z[s&~o].mean(0);Q=np.linalg.qr(W.T)[0];u=u-Q@(Q.T@u);u/=np.linalg.norm(u);p=Z@u
  c0=p[s&~o].mean();return u/(p[s&o].mean()-c0),c0/(p[s&o].mean()-c0)
u,c0=direc(A);q=Z@u-c0;print('projection overlap %.2f sd %.2f other %.2f sd %.2f'%(q[o].mean(),q[o].std(),q[~o].mean(),q[~o].std()))
for g in(1,2,3,3.5,4,4.5,5,6):
  W2=W.copy();W2[0]-=g*u;b2=b.copy();b2[0]+=g*c0;d=dm(W2,b2)
  cv=[]
  rng=np.random.default_rng(1)
  for _ in range(20):
    s=rng.random(300)<.5;v,c=direc(s);W3=W.copy();W3[0]-=g*v;b3=b.copy();b3[0]+=g*c;cv.append(met(dm(W3,b3),~s)-met(dm(W,b),~s))
  print(g,met(d,A).round(3),grp(d),'held-out gain',np.mean(cv,0).round(3),'worst',np.min(cv,0).round(3))
