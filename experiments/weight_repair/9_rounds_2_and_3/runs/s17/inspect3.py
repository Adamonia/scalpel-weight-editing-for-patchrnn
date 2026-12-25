import torch,model,numpy as np
torch.set_printoptions(linewidth=180,precision=2,sci_mode=False); np.set_printoptions(linewidth=180,precision=3,suppress=True)
F=torch.nn.functional
m=model.load(); x,y,_,_=model.diag(); y=torch.as_tensor(y)
with torch.no_grad():
    h=m.f(torch.from_numpy(x).unsqueeze(1)*5); g=h.mean(2)+h.max(2)[0]; lo=m.fc(g)
p=lo.argmax(1); ok=(p==y); pr=lo.softmax(1)
print('NLL',F.cross_entropy(lo,y).item(),'conf',pr.max(1)[0].mean().item(),'conf wrong',pr.max(1)[0][~ok].mean().item())
for T in (.5,.8,1.25,2): print(' T',T,F.cross_entropy(lo/T,y).item())
# mean logit matrix true class x logit
print('mean logit by true class\n',torch.stack([lo[y==c].mean(0) for c in range(10)]))
print('mean logit when true / not true, sd not true'); 
for c in range(10): print(c,'%.2f %.2f %.2f'%(lo[y==c,c].mean(),lo[y!=c,c].mean(),lo[y!=c,c].std()),'AUC %.3f'%((lo[y==c,c][:,None]>lo[y!=c,c][None]).float().mean()))
# bias test per class
for c in range(10):
    print('bias',c,[round(((lo+d*F.one_hot(torch.tensor(c),10)).argmax(1)==y).float().mean().item(),3) for d in (-1.5,-1,-.5,.5,1,1.5)])
# input features versus correctness
nz=np.array([(np.flatnonzero(a)[[0,-1]] if a.any() else [0,0]) for a in x]); L=nz[:,1]-nz[:,0]
rms=np.array([np.sqrt((a[s:e+1]**2).mean()) for a,(s,e) in zip(x,nz)]); pk=abs(x).max(1)
S=abs(np.fft.rfft(x,axis=1))**2; fr=np.fft.rfftfreq(x.shape[1],1/8000); cen=(S*fr).sum(1)/S.sum(1)
o=ok.numpy()
for n,v in (('start',nz[:,0]),('len',L),('rms',rms),('peak',pk),('centroid',cen)):
    q=np.quantile(v,[0,.2,.4,.6,.8,1]); 
    print(n,q,'acc by quintile',[round(o[(v>=q[i])&(v<=q[i+1])].mean(),2) for i in range(5)])
    print('   class median',[round(float(np.median(v[y.numpy()==c])),3) for c in range(10)])
# head columns / feature stats
W=m.fc.weight.detach(); print('feat mean range',g.mean(0).min(),g.mean(0).median(),g.mean(0).max(),'max z',((g-g.mean(0))/g.std(0)).max())
ctr=(W*(g.max(0)[0]-g.mean(0))).abs(); print('biggest head contributions',ctr.flatten().topk(6))
# class1 wrong
for i in torch.where((y==1)&~ok)[0].tolist(): print(i,'pred',p[i].item(),'len',L[i],'pk %.2f'%pk[i],lo[i])
# head alignment with class means of whitened features (diagnostic only)
M=torch.stack([g[y==c].mean(0) for c in range(10)]); Mc=M-M.mean(0); Wc=W-W.mean(0)
print('cos head row / class mean\n',F.normalize(Wc,dim=1)@F.normalize(Mc,dim=1).T)
d=torch.cdist(g,M); print('nearest-mean acc (diagnostic, in sample)',(d.argmin(1)==y).float().mean().item())
r=[(lambda P:P)(0)]
