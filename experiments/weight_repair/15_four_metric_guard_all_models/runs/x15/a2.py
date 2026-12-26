import torch,numpy as np,model as M
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();y=np.array(y);x=np.asarray(x,dtype=np.float32)
def f(z):
  with torch.no_grad(): return M.forward(m,z.astype(np.float32)).numpy()
L=f(x);p=L.argmax(1);e=p!=y
P=np.exp(L-L.max(1,keepdims=True));P/=P.sum(1,keepdims=True);print('conf ok/err',P.max(1)[~e].mean(),P.max(1)[e].mean(),'nll',-np.log(P[range(300),y]).mean())
print('class mean logits\n',np.array([L[y==k].mean(0) for k in range(10)]))
print('mean margin when wrong class',np.array([[ (L[y==k,k]-L[y==k,j]).mean() for j in range(10)] for k in range(10)]))
act=np.abs(x)>0.02*np.abs(x).max(1,keepdims=True)
first=act.argmax(1);last=5119-act[:,::-1].argmax(1)
S=np.abs(np.fft.rfft(x))**2;fr=np.fft.rfftfreq(5120,1/8000)
feats=dict(peak=np.abs(x).max(1),rms=x.std(1),dc=x.mean(1),first=first,length=last-first,last=last,cent=(S*fr).sum(1)/S.sum(1),hf=S[:,fr>3000].sum(1)/S.sum(1),lf=S[:,fr<80].sum(1)/S.sum(1),zeros=(x==0).mean(1),head=np.abs(x[:,:100]).mean(1),tail=np.abs(x[:,-100:]).mean(1))
for k,v in feats.items():
  q=np.argsort(np.argsort(v))*5//300
  print(k,'quint err',np.array([e[q==i].mean() for i in range(5)]),'range',np.percentile(v,[0,25,50,75,100]))
print('peak bins/line spectra',fr[S.mean(0).argsort()[-8:]])
for i in np.where(e)[0]: print(i,'y',y[i],'p',p[i],'conf %.2f py %.2f'%(P[i].max(),P[i,y[i]]),*['%s=%.3g'%(k,feats[k][i]) for k in('peak','rms','dc','length','cent','lf')])
def r(n,z):
  l=f(z);q=l.argmax(1);print(n,'acc %.3f'%(q==y).mean(),'pred',np.bincount(q,minlength=10),'agree %.2f'%(q==p).mean())
for g in(.25,.5,2,4): r('gain%g'%g,x*g)
r('neg',-x);r('peaknorm',x/np.abs(x).max(1,keepdims=True)*np.median(np.abs(x).max(1)));r('dc0',x-x.mean(1,keepdims=True))
for s in(-800,-200,-50,-3,3,50,200,800): r('shift%d'%s,np.roll(x,s,1))
rng=np.random.default_rng(0)
for s in(.002,.01,.03): r('noise%g'%s,x+rng.normal(0,s,x.shape))
print('zero input',f(np.zeros((1,5120))))
# pathway + unit ablation
o=m.f[11];H=[];h=o.register_forward_hook(lambda s,a,b:H.append(b.detach()));f(x);h.remove();H=H[0]
W=m.fc.weight.detach();b=m.fc.bias.detach()
print('mean only',((H.mean(2)@W.T+b).argmax(1).numpy()==y).mean(),'max only',((H.max(2)[0]@W.T+b).argmax(1).numpy()==y).mean())
for i in(0,3,6,9):
  w=m.f[i].weight.data;bi=m.f[i+1];res=[]
  for u in range(len(w)):
    G,B=bi.weight.data[u].item(),bi.bias.data[u].item();bi.weight.data[u]=0;bi.bias.data[u]=0
    res.append((f(x).argmax(1)==y).mean());bi.weight.data[u]=G;bi.bias.data[u]=B
  res=np.array(res);t=res.argsort();print('ablate f%d'%i,'best',t[-5:],res[t[-5:]],'worst',t[:5],res[t[:5]])
