import torch,collections,numpy as np
import model
F=torch.nn.functional
m=model.load();x,y,c,t=model.diag();y=torch.as_tensor(np.array(y))
H=[]
m.out.register_forward_hook(lambda a,i,o:H.append(i[0]))
with torch.no_grad(): L=model.forward(m,x)
H=H[0];p=L.argmax(1);ok=p==y
W=m.out.weight.data;b=m.out.bias.data;n=W.norm(dim=1)
Y=collections.Counter(y.tolist())
rank=(L>L.gather(1,y[:,None])).sum(1)
print('top1,2,3,5,10',[(rank<k).float().mean().item() for k in(1,2,3,5,10)],'mean conf',F.softmax(L,1).max(1)[0].mean())
print('feature norm',H.norm(dim=1).mean(), 'mean feat norm',H.mean(0).norm(), 'top dim |mean|',H.mean(0).abs().topk(4), H.std(0).topk(4))
print('acc by len',[(a,b_,ok[[i for i in range(300) if a<=len(x[i])<b_]].float().mean().item()) for a,b_ in((1,4),(4,7),(7,10),(10,14),(14,50))])
r=[]
for k,v in Y.most_common():
  s=y==k; print(c[k],k,'n',v,'hit',ok[s].sum().item(),'norm %.2f b %.2f maxL %.1f'%(n[k],b[k],L[:,k].max()),collections.Counter(c[q].split('.')[1] if c[q].split('.')[0]==c[k].split('.')[0] else c[q] for q in p[s&~ok].tolist()).most_common(3),rank[s].tolist()[:8])
print('first units',collections.Counter(w[0] for u in x for w in u).most_common(4))
