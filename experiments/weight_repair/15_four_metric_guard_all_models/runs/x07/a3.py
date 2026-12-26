from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.array(y);x=np.asarray(x)
A={}
for i in (2,5,8,11): m.f[i].register_forward_hook(lambda s,a,o,i=i:A.__setitem__(i,o.detach().numpy()))
with torch.no_grad(): o=forward(m,x).numpy()
p=o.argmax(1);ok=p==y
rms=np.sqrt((x**2).mean(1));q=np.argsort(rms);print("acc by rms quintile",[(rms[a].mean().round(4),ok[a].mean().round(2)) for a in np.array_split(q,5)])
L=np.array([np.nonzero(v)[0].max() if v.any() else 0 for v in x]);q=np.argsort(L);print("acc by len",[(L[a].mean().round(),ok[a].mean().round(2)) for a in np.array_split(q,5)])
print("onset",[int((v!=0).argmax()) for v in x[:12]],"end",L[:12])
S=abs(np.fft.rfft(x,axis=1))**2;S/=S.sum(1,keepdims=True);B=np.stack([S[:,a:a+160].sum(1) for a in range(0,2560,160)],1)
for k in range(10): print(k,"rms %.3f len %.0f dc %.4f first/last100 %.4f %.4f"%(rms[y==k].mean(),L[y==k].mean(),x[y==k].mean(),abs(x[y==k,:100]).mean(),abs(x[y==k,-100:]).mean()),"bands",B[y==k].mean(0))
f=np.fft.rfftfreq(5120,1/8000)
z=np.array([ (S[y==k].mean(0)/(S[y!=k].mean(0)+1e-6)).max() for k in range(10)]);print("narrowband class ratio",z)
print("errors: true,pred,rms,len");print([(int(y[i]),int(p[i]),round(float(rms[i]),3),int(L[i])) for i in np.nonzero(~ok)[0]])
# weight outliers
for i in (0,3,6,9):
  w=m.f[i].weight.detach();u,s,vt=torch.linalg.svd(w.flatten(1),full_matrices=False);n=np.prod(w.shape[1:]);sg=w.std().item();k=w.shape[0]
  print("conv",i,"sv",s[:8].numpy(),"MP edge",sg*(n**.5+k**.5),"u1 top",u[:,0].abs().topk(4),"|u| kurt",[(float((u[:,j]**4).mean()*k)) for j in range(3)])
  t=w.abs().flatten().topk(8);print([(tuple(int(v) for v in np.unravel_index(j,w.shape)),round(w.flatten()[j].item(),3)) for j in t.indices])
W=m.fc.weight.detach().numpy();h=A[11];Mn,Mx=h.mean(2),h.max(2)
print("pool contributions acc: mean only",((Mn@W.T).argmax(1)==y).mean(),"max only",((Mx@W.T).argmax(1)==y).mean())
print("dead/hot final",Mx.mean(0).min(),Mx.mean(0).max(),Mn.mean(0).max())
# bias and class-scale sensitivity
for k in range(10):
  r=[]
  for d in (-1,-.5,.5,1):
    oo=o.copy();oo[:,k]+=d;r.append(round(float((oo.argmax(1)==y).mean()-ok.mean()),3))
  print("bias",k,r,end='; ')
print()
for (a,b) in [(2,3),(6,3),(1,4),(1,5),(1,9)]:
  d=o[:,a]-o[:,b];print(a,b,"margin a",np.sort(d[y==a])[[0,3,8,15]],"b",np.sort(d[y==b])[[-1,-4,-8,-15]])
# row/filter shuffles: polarity vs BN and random halves for sampling noise
print("acc 95% CI +-",1.96*(ok.mean()*(1-ok.mean())/300)**.5)
