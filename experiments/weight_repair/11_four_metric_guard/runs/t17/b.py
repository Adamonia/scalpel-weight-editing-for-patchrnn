import numpy as np,torch,model as M
m=M.load();x,y,n,t=M.diag();y=np.asarray(y);x=np.asarray(x)
sd=m.state_dict()
for k,v in sd.items():
    if v.ndim==2:
        a=v.numpy();z=(a-a.mean())/a.std();i=np.argsort(-np.abs(z).ravel())[:6]
        print(k,'maxz',[(tuple(int(q) for q in np.unravel_index(j,a.shape)),round(float(a.ravel()[j]),3),round(float(z.ravel()[j]),1)) for j in i],'kurt %.1f'%(z**4).mean(),'zeros',int((a==0).sum()))
        s=np.linalg.svd(a,compute_uv=False);print('  sv',np.round(s[:6],2))
X,E=M.FEATURES,M.EDGES
with torch.no_grad():
    def run(h,start):
        for i in range(start,3):
            h=m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
            if i<2:h=h.relu()
        return h
    deg=torch.bincount(E[1],minlength=len(X)).numpy()
    out=run(X,0)[x];p=out.argmax(1).numpy()
    for lo,hi in ((0,1),(2,3),(4,9),(10,999)):
        s=(deg[x]>=lo)&(deg[x]<=hi);print('deg',lo,hi,s.sum(),(p[s]==y[s]).mean() if s.sum() else 0)
    pr=out.softmax(1).max(1).values.numpy();print('conf',pr.mean(),'nll',torch.nn.functional.cross_entropy(out,torch.tensor(y)).item())
    print('logit mean per class',out.mean(0),'bias fit: pred counts',np.bincount(p),np.bincount(y))
    H=[X]
    for i in range(2): H.append((m.own[i](H[-1])+m.nb[i](torch.zeros_like(H[-1]).index_add_(0,E[1],H[-1][E[0]]))).relu())
    base=(p==y).mean()
    for L in (1,2):
        r=[]
        for u in range(64):
            h=H[L].clone();h[:,u]=0;q=run(h,L)[x]
            r.append(((q.argmax(1).numpy()==y).mean()-base,torch.nn.functional.cross_entropy(q,torch.tensor(y)).item(),u))
        print('L',L,'best ablate acc',[(u,round(float(a),3),round(c,3)) for a,c,u in sorted(r,reverse=True)[:5]],'best nll',[(u,round(float(a),3),round(c,3)) for a,c,u in sorted(r,key=lambda t:t[1])[:5]])
