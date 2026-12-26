from model import *
from collections import Counter
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.array(y);x=np.asarray(x)
A={};m.fc.register_forward_hook(lambda s,a,o:A.__setitem__('h',a[0].detach()))
def ev(x):
  with torch.no_grad(): return forward(m,x).numpy()
o=ev(x);h=A['h'].numpy();p=o.argmax(1);print("std logits",o.std(0))
W=m.fc.weight.detach().numpy();n=W/np.linalg.norm(W,axis=1,keepdims=True);print("fc cos\n",n@n.T);print("fc sv",np.linalg.svd(W)[1],"colmean",W.sum(0)[:8])
print("fc col norm",np.sort(np.linalg.norm(W,axis=0))[[0,1,2,-3,-2,-1]],"sort absW",np.sort(abs(W).ravel())[-12:])
M=np.stack([h[y==k].mean(0) for k in range(10)]);D=M-M.mean(0)
Sw=np.cov((h-M[y]).T)+.3*np.eye(128)*np.var(h-M[y],axis=0).mean();L=np.linalg.solve(Sw,D.T).T
f=lambda a,b:((a-a.mean(0))*(b-b.mean(0))).sum(1)/np.linalg.norm(a-a.mean(0),axis=1)/np.linalg.norm(b-b.mean(0),axis=1)
print("fc~centroid cos",f(W,D));print("fc~LDA cos",f(W,L))
# leave-one-out ncm
q=[]
for i in range(300):
  MM=M.copy();k=y[i];nk=(y==k).sum();MM[k]=(M[k]*nk-h[i])/(nk-1);q.append(((h[i]-MM)**2).sum(1).argmin())
q=np.array(q);print("ncm loo",(q==y).mean(),[(q[y==k]==k).mean().round(2) for k in range(10)])
pr=np.exp(o-o.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True)
print("conf ok/err",pr.max(1)[p==y].mean(),pr.max(1)[p!=y].mean(),"NLL",-np.log(pr[range(300),y]).mean(),"mean prob",pr.mean(0),"prior",np.bincount(y)/300)
for k in range(10):
  b=[o[y==k][:,k].mean(),np.delete(o[y==k],k,1).max(1).mean()];print(k,"own/other",np.array(b),end=';')
print();print("rms",np.sqrt((x**2).mean(1))[:10],"absmax",abs(x).max(),"active len",[np.mean([(abs(v)>.02*abs(v).max()).nonzero()[0].max() for v in x[y==k]]).round() for k in range(10)])
for g in (.25,.5,2,4): print("gain",g,(ev(x*g).argmax(1)==y).mean())
for s in (-400,-100,-3,3,100,400): print("shift",s,(ev(np.roll(x,s,1)).argmax(1)==y).mean())
print("neg",(ev(-x).argmax(1)==y).mean())
S=torch.load("weights.pt",weights_only=True)
for k,v in S.items():
  if v.dim()>0:
    v=v.float();z=(v-v.mean())/v.std();print(k,tuple(v.shape),"std %.4f kurt %.2f max|z| %.1f uniq %d/%d"%(v.std(),(z**4).mean(),z.abs().max(),len(v.unique()),v.numel()),end=' ')
    if v.dim()==3: print("tap",v.pow(2).mean((0,1)).sqrt().numpy()[:40])
    else: print()
  else: print(k,v)
# channel ablation at each layer
base=(p==y).mean();bn=-np.log(pr[range(300),y]).mean();yt=torch.tensor(y)
for i in (2,5,8,11):
  r=[]
  for ch in range(m.f[i-1].num_features):
    def hk(s,a,out,ch=ch): out=out.clone();out[:,ch]=out[:,ch].mean();return out
    H=m.f[i].register_forward_hook(hk);oo=torch.tensor(ev(x));H.remove()
    r.append((F.cross_entropy(oo,yt).item()-bn,(oo.argmax(1)==yt).float().mean().item()-base,ch))
  r.sort();print("abl",i,"best",[(a[2],round(a[0],3),round(a[1],3)) for a in r[:6]],"worst",[(a[2],round(a[0],3),round(a[1],3)) for a in r[-4:]])
