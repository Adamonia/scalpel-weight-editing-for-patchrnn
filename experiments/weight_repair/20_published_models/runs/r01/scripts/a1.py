import model as M,torch,numpy as np
m=M.load();X,y,c,t=M.diag();y=np.array(y);print(c,np.bincount(y),t[:6] if t else None)
raw=[];h=m.out.register_forward_hook(lambda a,b,o:raw.append(o))
l=M.forward(m,X).numpy();p=l.argmax(1);C=np.zeros((2,2),int);np.add.at(C,(y,p),1);print(C,(p==y).mean())
r=torch.cat(raw).numpy();print('raw mean',r.mean(0),r.std(0),np.bincount(r.argmax(1)))
v=[w.strip('\n') for w in open('vocab.txt')]
for i in range(8):print(y[i],p[i],l[i].round(2),' '.join(v[k] for k in X[i]))
print('len',np.percentile([len(x) for x in X],[0,50,100]))
for n,q in m.named_parameters():
  q=q.float();s=f'{n:18} {tuple(q.shape)} mean {q.mean():.4f} std {q.std():.4f} max {q.abs().max():.3f}'
  if q.dim()==2:
    for nm,a in(('row',q.norm(dim=1)),('col',q.norm(dim=0))):
      z=(a-a.median())/(a-a.median()).abs().median();k=z.abs().topk(min(3,len(z))).indices
      s+=f' | {nm} med {a.median():.3f} min {a.min():.3f} max {a.max():.3f} top '+' '.join(f'{int(i)}:{a[i]:.2f}' for i in k)
    s+=f' zeros {(q==0).sum().item()}'
  print(s)
print(m.out.weight.norm(dim=1),m.out.bias)
