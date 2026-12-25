import torch,model,numpy as np,collections
torch.set_grad_enabled(False)
x,y,cn,_=model.diag(); y=np.asarray(y); m=model.load()
print(np.asarray(x).shape,len(set(y.tolist())))
S=model.stored
def acc(m):
    p=torch.cat([model.forward(m,x[i:i+50]) for i in range(0,300,50)]); return (p.argmax(1).numpy()==y).mean(),p
sd=m.state_dict()
print('%-26s %6s %8s %8s %8s'%('layer','uniq','relerr','maxratio','deadfrac'))
for n,w in sd.items():
    if w.dim()<2: continue
    q=S(w); f=w.reshape(w.shape[0],-1); r=f.abs().max(1).values
    top=torch.sort(w.abs().flatten(),descending=True).values
    print('%-26s %6d %.4f'%(n,w.unique().numel(),((q-w).norm()/w.norm())),'chrange %.3g/%.3g/%.3g'%(r.min(),r.median(),r.max()),'top',[round(v,2) for v in top[:4].tolist()],'zero-rows %.3f'%((q.reshape(q.shape[0],-1)==0).all(1).float().mean()), 'argmaxrow',int(r.argmax()))
a,pq=acc(m); print('6bit',a)
for b in (8,):
    model.stored=lambda w,b=b:S(w,b); print(b,acc(m)[0])
model.stored=lambda w:w; a,pf=acc(m); print('float',a)
# per layer float-only quant one layer
