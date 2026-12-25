import torch,numpy as np,model as M
from collections import Counter
m=M.load();x,y,c,t=M.diag();y=np.array(y)
print(x[0],t[0] if t else None,len(c))
with torch.no_grad(): L=M.forward(m,x)
p=L.argmax(1).numpy();print('acc',(p==y).mean(),'classes in diag',len(set(y)))
for n,w in m.state_dict().items():
    w=w.float();s=f'{n:40s}{tuple(w.shape)} mean {w.mean():.4f} std {w.std():.4f} max {w.abs().max():.3f}'
    if w.dim()==2:
        for a,nm in((1,'row'),(0,'col')):
            q=w.norm(dim=a);z=(q-q.median())/(1.4826*(q-q.median()).abs().median()+1e-9)
            k=z.abs().topk(min(4,len(z))).indices.tolist();s+=f'\n    {nm} med {q.median():.3f} '+str([(i,round(q[i].item(),3),round(z[i].item(),1)) for i in k])
    else:
        z=(w-w.median())/(1.4826*(w-w.median()).abs().median()+1e-9);k=z.abs().topk(min(4,len(z))).indices.tolist();s+=f'\n    '+str([(i,round(w[i].item(),3),round(z[i].item(),1)) for i in k])
    print(s)
cy,cp=Counter(y.tolist()),Counter(p.tolist())
print('overpred',sorted([(cp[i]-cy[i],i,c[i],cy[i],cp[i]) for i in range(193)])[::-1][:8])
print('underpred',sorted([(cp[i]-cy[i],i,c[i],cy[i],cp[i]) for i in range(193)])[:8])
print('confusions',Counter((c[a],c[b]) for a,b in zip(y.tolist(),p.tolist()) if a!=b).most_common(20))
for i in np.where(p!=y)[0][:45]: print(t[i] if t else x[i],'|',c[y[i]],'->',c[p[i]],round((L[i,p[i]]-L[i,y[i]]).item(),2))
