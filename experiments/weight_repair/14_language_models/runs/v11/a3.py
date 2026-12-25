import copy
src=open('a2.py').read().split("print('base'")[0];exec(src)
dd=d.numpy()[x]
def pd(l):
  p=l.argmax(1).numpy();return 'deg1 %.3f 2-4 %.3f 5-9 %.3f 10+ %.3f'%tuple((p==y)[k].mean() for k in [dd==1,(dd>1)&(dd<5),(dd>4)&(dd<10),dd>9])
print(met(M.forward(m,x)),pd(M.forward(m,x)))
for i in range(3):
  o,w=m.own[i].weight,m.nb[i].weight;print(i,'cos own/nb %.3f'%F_ if 0 else (i,'cos',float((o*w).sum()/o.norm()/w.norm()),'row cos mean',float(torch.nn.functional.cosine_similarity(o,w,dim=1).mean())))
# neighbour capping: keep at most k incoming edges per node
g=torch.Generator().manual_seed(0);r=torch.randperm(E.shape[1],generator=g);er=E[:,r];o=torch.argsort(er[1],stable=True);es=er[:,o]
st=torch.cumsum(d.long(),0)-d.long();rk=torch.arange(E.shape[1])-st[es[1]]
for k in [0,1,2,3,5,10,20]:
  l=m(X,es[:,rk<k])[x];print('cap',k,met(l),pd(l))
ds=d[E[0]];
for k in [2,5,20]:l=m(X,E[:,ds<=k])[x];print('only senders deg<=',k,met(l),pd(l))
print('-- grid nb scales')
res=[]
for a in [.05,.1,.2,.3,.5,1]:
  for b in [.05,.1,.2,.3,.5,1]:
    for c in [.05,.1,.2,.3,.5,1]:
      q=copy.deepcopy(m)
      for i,s in enumerate((a,b,c)):q.nb[i].weight*=s
      l=M.forward(q,x);res.append(((l.argmax(1).numpy()==y).mean(),a,b,c,met(l)))
res.sort(reverse=True);[print(r[1:]) for r in res[:12]]
R=np.array([r[:4] for r in res]);
for j in (1,2,3):print('marg',j,[(s,round(R[R[:,j]==s,0].mean(),3)) for s in [.05,.1,.2,.3,.5,1]])
print('-- nb = b*nb + a*own')
for b in [0,.1,.2]:
  for a in [.05,.1,.2,.3,.5,1]:
    q=copy.deepcopy(m)
    for i in range(3):q.nb[i].weight.copy_(b*m.nb[i].weight+a*m.own[i].weight)
    l=M.forward(q,x);print(b,a,met(l),pd(l))
