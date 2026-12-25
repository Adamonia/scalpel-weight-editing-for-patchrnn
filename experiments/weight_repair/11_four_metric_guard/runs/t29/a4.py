import torch,model,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load(); x,y,_,_=model.diag(); X=torch.from_numpy(x)
P={k:v.detach().numpy().copy() for k,v in m.state_dict().items()}
j=27; print('default=yes col: max %.4f bound %.4f std %.4f init std %.4f'%(abs(P['l1.weight'][:,j]).max(),63**-.5,P['l1.weight'][:,j].std(),(3*63)**-.5))
def run(P,x=x,ab=None):
    h=x; A=[]
    for i,n in enumerate(['l1','l2','l3']):
        h=np.maximum(h@P[n+'.weight'].T+P[n+'.bias'],0)
        if ab and ab[0]==i: h=h.copy(); h[:,ab[1]]=ab[2]
        A.append(h)
    o=h@P['out.weight'].T+P['out.bias']; return o[:,1]-o[:,0],A
def met(M):
    p=M>0; pr=np.clip(M,-30,30); return (p==y).mean(),.5*(p[y==1].mean()+(~p)[y==0].mean()),np.log1p(np.exp(-(2*y-1)*pr)).mean()
M,A=run(P); print('base acc/bal/ce',met(M))
for i,n in enumerate(['l1','l2','l3']):
    W=P[n+'.weight']; b=W.shape[1]**-.5; ex=np.maximum(abs(W)-b,0); dead=A[i].max(0)==0
    print(n,'bound %.4f'%b,'frac over %.3f'%(ex>0).mean(),'dead-row frac over',np.round((ex[dead]>0).mean(1),3) if dead.any() else '-')
    pk=(W**4).mean()/(W**2).mean()**2; print('  kurt %.2f'%pk,'largest |w|',np.sort(abs(W).ravel())[-6:],'bias max',abs(P[n+'.bias']).max())
    r=[]
    for u in range(128):
        a=met(run(P,ab=(i,u,0.))[0]); c=met(run(P,ab=(i,u,A[i][:,u].mean()))[0]); r.append((a[0],a[2],c[0],c[2]))
    r=np.array(r); b0=met(M)
    print('  zero-ablation acc delta min/max %.3f %.3f ce delta min/max %.3f %.3f best unit %d'%((r[:,0]-b0[0]).min(),(r[:,0]-b0[0]).max(),(r[:,1]-b0[2]).min(),(r[:,1]-b0[2]).max(),r[:,1].argmin()))
    print('  mean-ablation acc delta max %.3f ce min %.3f; units acc>+.01: %d'%((r[:,2]-b0[0]).max(),(r[:,3]-b0[2]).min(),(r[:,2]-b0[0]>.01).sum()))
    # sign consistency: activation-label corr vs downstream weight
    if n=='l3':
        w=P['out.weight'][1]-P['out.weight'][0]; al=~dead; c=np.array([np.corrcoef(A[i][:,u],y)[0,1] for u in np.where(al)[0]]); print('  out-weight vs act-label corr r=%.3f'%np.corrcoef(w[al],c)[0,1],'opposed strong',[(int(u),round(float(w[u]),3),round(float(cc),2)) for u,cc in zip(np.where(al)[0],c) if w[u]*cc<-.02])
w=P['out.weight']; print('out bound .0884 sum rows',np.abs(w[0]+w[1]).mean(),np.abs(w[1]-w[0]).mean())
# logistic-free baseline: ability of single known features
for j,n in [(62,'nr.employed'),(58,'emp'),(61,'eur')]:
    print(n,max(max(((x[:,j]<t)==y).mean() for t in np.unique(x[:,j])),0))
# bootstrap CI of accuracy and paired gain of bias shift
rng=np.random.default_rng(0); B=rng.integers(0,300,(2000,300)); ok=(M>0)==y; print('acc CI',np.quantile(ok[B].mean(1),[.025,.975]))
for s in (-.6,-.3): d=((M+s>0)==y).astype(float)-ok; print('bias shift',s,'gain CI',np.quantile(d[B].mean(1),[.025,.975]))
p=1/(1+np.exp(-M)); d=y-p; print('mean residual %.3f +- %.3f'%(d.mean(),d.std()/300**.5))
for T in (.7,1,1.3,1.6): print('T',T,met(M/T)[2])
