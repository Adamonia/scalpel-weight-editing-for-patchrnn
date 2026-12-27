import time,torch,numpy as np,model as M
T=time.time();x,y,c,t=M.diag();y=np.array(y);s=np.load(M.HERE+'s.npy');n=np.array([len(i) for i in x])
def met(s,y):
    p=s>0;tp=(p&(y==1)).sum();tn=(~p&(y==0)).sum();fp=(p&(y==0)).sum();fn=(~p&(y==1)).sum()
    return np.array([(tp+tn)/len(y),(tp/(tp+fn)+tn/(tn+fp))/2,(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))/2,(tp*tn-fp*fn)/np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)+1e-9)])
rng=np.random.default_rng(0);B=[rng.integers(0,300,300) for _ in range(1000)]
for b in (-1,0,.5,1,1.5,2,2.24,2.5,3,3.5,3.77,4,4.5,5):
    g=np.array([met(s[i]+b,y[i])-met(s[i],y[i]) for i in B])
    print('bias+%.2f'%b,met(s+b,y).round(4),'short/long acc',[((s+b>0)==y)[k].mean().round(3) for k in (n<25,n>=25)],'P(all four up) %.2f'%(g>0).all(1).mean())
p=1/(1+np.exp(-s))
for a,b in((-9,-6),(-6,-4),(-4,-2),(-2,0),(0,2),(2,4),(4,9)):
    k=(s>=a)&(s<b);print('logit bin',a,b,k.sum(),'mean p %.3f observed %.3f'%(p[k].mean(),y[k].mean()))
m=M.load();h={};mx=[]
for l,L in enumerate(m.layers):
    L.up.register_forward_hook(lambda _,i,o,l=l:h.setdefault(('u',l),[]).append(torch.nn.functional.gelu(o).abs().amax((0,1))))
    L.o.register_forward_hook(lambda _,i,o,l=l:h.setdefault(('a',l),[]).append(torch.stack([i[0].view(*i[0].shape[:2],12,64).norm(dim=-1).mean((0,1)),]).squeeze(0)))
    L.register_forward_hook(lambda _,i,o,l=l:h.setdefault(('h',l),[]).append(torch.stack([o[:,0].norm(dim=-1).mean(),o[:,0].std(0).mean()])))
idx=[i for i in range(300) if n[i]<30][::4];M.forward(m,[x[i] for i in idx])
for l,L in enumerate(m.layers):
    u=torch.stack(h['u',l]).amax(0);a=torch.stack(h['a',l]).mean(0);r=torch.stack(h['h',l]).mean(0)
    U=torch.nn.functional.normalize(L.up.weight,dim=1);C=U@U.T;C.fill_diagonal_(0)
    zero=[(k,int((w==0).sum())) for k,w in L.named_parameters() if (w==0).sum()>5 and k!='k.bias']
    print(l,'dead',int((u<.05).sum()),'maxact %.1f'%u.max(),'head out',a.numpy().round(1),'cls norm/std',r.numpy().round(2),'dup neurons',int((C.abs()>.95).sum()),'zeros',zero)
for nm,w in (('pre',m.pre.weight),('out',m.out.weight)):
    v=torch.linalg.svdvals(w);print(nm,'sv',v[:8].numpy().round(2),'min %.4f'%v[-1])
print('out cos',torch.corrcoef(m.out.weight).numpy().round(2)[0],'t%.0f'%(time.time()-T))
