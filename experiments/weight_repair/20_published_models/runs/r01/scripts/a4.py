from a3 import *
# diagnosis only: held-out mean-difference readability of the label inside the full-overlap group, per layer
def cls(k):
  o=torch.zeros(300,768)
  for j,h in zip(B,H[k]):o[j]=h[:,0]
  return o.numpy()
S=[cls(k) for k in range(7)];ids=np.where(sp)[0];rng=np.random.default_rng(0)
for k in range(1,7):
  z=S[k];r=[]
  for _ in range(20):
    p=rng.permutation(ids);tr=np.zeros(300,bool);tr[p[:len(p)//2]]=1;te=sp&~tr
    a,b=z[tr&(y==1)],z[tr&(y==0)];sd=np.sqrt((a.var(0)+b.var(0))/2)+1e-3
    r.append((auc(z@(a.mean(0)-b.mean(0)),te),auc(z@((a.mean(0)-b.mean(0))/sd**2),te)))
  print('layer',k,'readability inside overlap group, md / diag-lda',np.mean(r,0).round(3))
d0=run(0);rep('base',d0)
# whole-block scales
for k,l in enumerate(m.layers):
  for n in('o','down'):
    p=getattr(l,n)
    for g in(.5,1.5):
      w,b=p.weight.clone(),p.bias.clone();p.weight.mul_(g);p.bias.mul_(g);rep(f'L{k}.{n}x{g}',run(k));p.weight.copy_(w);p.bias.copy_(b)
# MLP neurons at [CLS]: label-free contrast full overlap group vs others, then causal ablation of the strongest
for k in(3,4,5):
  A=np.zeros((300,3072));l=m.layers[k]
  for j,h,x in zip(B,H[k],T):
    f=lambda q:q(h).view(*h.shape[:2],12,64).transpose(1,2)
    a=torch.nn.functional.scaled_dot_product_attention(f(l.q),f(l.k),f(l.v),attn_mask=(x!=0)[:,None,None]).transpose(1,2).reshape(h.shape)
    A[j]=torch.nn.functional.gelu(l.up(l.norm1(h+l.o(a))[:,0])).numpy()
  e=(A[sp].mean(0)-A[~sp].mean(0))*l.down.weight.norm(dim=0).numpy()
  for n in np.argsort(-abs(e))[:8]:
    w=l.down.weight[:,n].clone();l.down.weight[:,n]=0
    d=run(k);print('  act overlap/other %.2f %.2f; margin shift hN %.2f hE %.2f mnli %.2f'%(A[sp,n].mean(),A[~sp,n].mean(),(d-d0)[sp&(y==0)].mean(),(d-d0)[sp&(y==1)].mean(),(d-d0)[~sp].mean()))
    rep(f'L{k}N{n}x0',d);l.down.weight[:,n]=w
