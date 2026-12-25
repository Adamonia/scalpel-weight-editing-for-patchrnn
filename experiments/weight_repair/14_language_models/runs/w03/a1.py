from model import *
from collections import Counter
m=load();X,y,C,T=diag();y=np.array(y)
print(len(X),T[:3] if T else None,max(map(len,X)))
sd=m.state_dict()
for n in ['word','pos','norm','out']:
  for k in ['weight','bias']:
    p=sd.get(n+'.'+k)
    if p is None: continue
    r=p.norm(dim=-1) if p.ndim>1 else p.abs()
    print(n,k,p.dtype,tuple(p.shape),'std %.4f max %.3f'%(p.std(),p.abs().max()),'rownorm min %.3f med %.3f max %.3f'%(r.min(),r.median(),r.max()),'argtop',r.topk(5).indices.tolist(),'argmin',(-r).topk(5).indices.tolist(),'nan',int((~p.isfinite()).sum()))
for part in ['q','k','v','o','up','down','norm1','norm2']:
  for k in ['weight','bias']:
    print(part,k)
    for i in range(12):
      p=sd[f'layers.{i}.{part}.{k}']
      s='%2d std %.4f mean %.4f max %.3f'%(i,p.std(),p.mean(),p.abs().max())
      if p.ndim>1:
        r=p.norm(dim=1);c=p.norm(dim=0);z=lambda v:((v-v.median())/(v-v.median()).abs().median())
        s+=' row[%.2f %.2f %.2f] col[%.2f %.2f %.2f]'%(r.min(),r.median(),r.max(),c.min(),c.median(),c.max())
        if part in'qkvo':
          h=(p if part!='o' else p.T).reshape(12,64,768).norm(dim=(1,2));s+=' heads '+' '.join('%.1f'%a for a in h)
      print(s)
L=forward(m,X);torch.save(L,'base_logits.pt');p=L.argmax(1).numpy()
print('acc',(p==y).mean(),'classes in y',len(set(y)))
print('pred top',[(C[a],n) for a,n in Counter(p[p!=y]).most_common(12)])
for i in np.where(p!=y)[0]: print(i,C[y[i]],'->',C[p[i]],'rank',int((L[i]>L[i,y[i]]).sum()),'%.2f %.2f'%(L[i].max(),L[i,y[i]]),(T[i] if T else X[i]))
