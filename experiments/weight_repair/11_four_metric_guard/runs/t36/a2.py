import model,torch,numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=220)
m=model.load();x,y,c,_=model.diag();y=np.asarray(y);x=np.asarray(x)
sd=m.state_dict();fc=sd['fc.weight'].numpy();b=sd['fc.bias'].numpy()
with torch.no_grad():
    h=m.f(torch.from_numpy(x).unsqueeze(1)*5);avg=h.mean(2).numpy();mx=h.max(2)[0].numpy()
f=avg+mx;z=f@fc.T+b;p=z.argmax(1)
P=np.exp(z-z.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
print('NLL',-np.log(P[range(300),y]).mean(),'mean conf',P.max(1).mean())
mu=np.stack([f[y==k].mean(0) for k in range(10)]);g=mu-mu.mean(0)
W=fc-fc.mean(0)
cos=lambda A,B:(A/np.linalg.norm(A,axis=1,keepdims=True))@(B/np.linalg.norm(B,axis=1,keepdims=True)).T
print('cos fc rows vs class centroid dev');print(cos(W,g));print('cos fc-fc');print(cos(W,W));print('cos centroids');print(cos(g,g))
print('class mean logits');print(np.stack([z[y==k].mean(0) for k in range(10)]))
print('recall',[(p[y==k]==k).mean().round(2) for k in range(10)],'precision',[(y[p==k]==k).mean().round(2) for k in range(10)],'mean P',P.mean(0),'prior',np.bincount(y)/300)
# duplicates / outliers
for n in('f.0','f.3','f.6','f.9'):
    w=sd[n+'.weight'].flatten(1).numpy();C=cos(w,w);np.fill_diagonal(C,0);s=np.linalg.svd(w,compute_uv=False)
    print(n,'max dup',C.max().round(2),C.min().round(2),np.unravel_index(C.argmax(),C.shape),'sv',s[:4],s[-4:],'zeros',(w==0).sum(),'uniq',len(np.unique(w)),w.size)
    k=sd[n+'.weight'].numpy();print('  tap norm',np.sqrt((k**2).mean((0,1))))
    kz=((w-w.mean())/w.std());print('  kurt',(kz**4).mean().round(2),'top|z|',np.sort(abs(kz).ravel())[-6:])
print('fc sv',np.linalg.svd(fc,compute_uv=False),'zeros',(fc==0).sum(),'colnorm',np.sort(np.linalg.norm(fc,axis=0))[[0,1,2,64,-3,-2,-1]])
# input properties vs error
rms=np.sqrt((x**2).mean(1));pk=abs(x).max(1);ln=np.array([(np.nonzero(abs(r)>1e-6)[0].max()+1) if r.any() else 0 for r in x]);st=np.array([np.nonzero(abs(r)>1e-6)[0].min() for r in x])
dc=x.mean(1);sp=abs(np.fft.rfft(x))**2;cen=(sp*np.arange(sp.shape[1])).sum(1)/sp.sum(1)*8000/5120
for n,v in dict(rms=rms,peak=pk,length=ln,start=st,dc=dc,centroid=cen).items():
    q=np.argsort(v,kind='stable');print(n,'range',v.min(),np.median(v),v.max(),'acc by quintile',[(p[i]==y[i]).mean().round(2) for i in np.array_split(q,5)],'corr with y1-hot max',max(abs(np.corrcoef(v,y==k)[0,1]) for k in range(10)).__round__(2))
e=np.where(p!=y)[0]
for i in e: print(i,'y',y[i],'p',p[i],'P(y) %.2f P(p) %.2f rms %.3f len %d cen %d'%(P[i,y[i]],P[i,p[i]],rms[i],ln[i],cen[i]))
