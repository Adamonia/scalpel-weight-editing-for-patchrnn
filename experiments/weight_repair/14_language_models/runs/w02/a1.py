import torch,numpy as np,model as M,collections
m=M.load();X,y,c,t=M.diag();y=np.array(y)
sd=m.state_dict()
print("bad",[k for k,v in sd.items() if not torch.isfinite(v).all()])
raw=torch.load("weights.pt",weights_only=True,mmap=True);print({str(v.dtype) for v in raw.values()})
for n in ['q.weight','k.weight','v.weight','o.weight','up.weight','down.weight','norm1.weight','norm2.weight','q.bias','k.bias','v.bias','o.bias','up.bias','down.bias','norm1.bias','norm2.bias']:
    r=[]
    for l in range(12):
        w=sd[f'layers.{l}.{n}'];s=f'{w.std():.4f}/{w.abs().max():.2f}'
        if w.dim()==2:
            a=w.norm(dim=1);b=w.norm(dim=0);s+=f'/{a.min()/a.median():.2f},{a.max()/a.median():.2f}/{b.min()/b.median():.2f},{b.max()/b.median():.2f}'
        r.append(s)
    print(n,' '.join(r))
for n in ['word.weight','pos.weight','norm.weight','norm.bias','out.weight','out.bias']:
    w=sd[n];print(n,w.std().item(),w.mean().item(),w.abs().max().item())
    if w.dim()==2: a=w.norm(dim=1);v,i=a.sort();print(' rows lo',list(zip(i[:8].tolist(),v[:8].tolist())),'hi',list(zip(i[-8:].tolist(),v[-8:].tolist())),'med',a.median().item())
v,i=sd['out.bias'].sort();print('bias',v[:6],i[:6],v[-6:],i[-6:])
L=M.forward(m,X);p=L.argmax(1).numpy();np.save('logits0.npy',L.numpy())
print('acc',(p==y).mean(),'nclasses y',len(set(y)),'pred',len(set(p)))
print('mean logits top',L.mean(0).topk(6),'low',(-L.mean(0)).topk(6))
print('pred excess',[(c[k],k,n,(y==k).sum()) for k,n in collections.Counter(p).most_common(12)])
for i in np.where(p!=y)[0]: print(i,c[y[i]],y[i],'->',c[p[i]],p[i],'|',t[i] if t else len(X[i]),'| rank',int((L[i]>L[i,y[i]]).sum()),round(float(L[i].max()-L[i,y[i]]),2))
