from model import *
m=load();sd=m.state_dict()
# rows (output dims) of o / down with atypically small or large norm relative to other layers
for part in ['o','down']:
  R=torch.stack([sd[f'layers.{i}.{part}.weight'].norm(dim=1) for i in range(12)]).log()
  Z=R-R.median(1,keepdim=True)[0];Z=Z-Z.median(0,keepdim=True)[0]
  for i in range(12):
    t=Z[i].abs().topk(5);print(part,i,[(d,round(Z[i,d].item(),2)) for d in t.indices.tolist()],'sd %.3f'%Z[i].std())
for part in ['q','k','v','up']:
  R=torch.stack([sd[f'layers.{i}.{part}.weight'].norm(dim=0) for i in range(12)]).log()
  Z=R-R.median(1,keepdim=True)[0];Z=Z-Z.median(0,keepdim=True)[0]
  for i in range(12):
    t=Z[i].abs().topk(5);print(part,i,[(d,round(Z[i,d].item(),2)) for d in t.indices.tolist()],'sd %.3f'%Z[i].std())
# neuron up/down norm match
for i in range(12):
  u=sd[f'layers.{i}.up.weight'].norm(dim=1).log();d=sd[f'layers.{i}.down.weight'].norm(dim=0).log()
  a=np.corrcoef(u,d)[0,1];c=torch.nn.functional.cosine_similarity(sd[f'layers.{i}.up.weight'],sd[f'layers.{i}.down.weight'].T)
  hv=sd[f'layers.{i}.v.weight'].reshape(12,64,768).norm(dim=2).flatten().log();ho=sd[f'layers.{i}.o.weight'].norm(dim=0).log()
  hq=sd[f'layers.{i}.q.weight'].norm(dim=1).log();hk=sd[f'layers.{i}.k.weight'].norm(dim=1).log()
  print(i,'corr up-down %.3f cos mean %.3f sd %.3f; corr v-o %.3f; corr q-k %.3f'%(a,c.mean(),c.std(),np.corrcoef(hv,ho)[0,1],np.corrcoef(hq,hk)[0,1]))
  q=(hv-ho).reshape(12,64).mean(1);qk=(hq-hk).reshape(12,64).mean(1);print('   v-o',np.round(q.numpy(),2),'q-k',np.round(qk.numpy(),2))
# activations
X,y,C,T=diag();y=np.array(y);st=[[] for _ in range(12)]
def hk(i):
  def f(mod,a,out):
    x,mask=a;w=mask[:,0,0];q,k=[l(x).view(*x.shape[:2],12,64).transpose(1,2) for l in(mod.q,mod.k)]
    A=(q@k.transpose(2,3)/8).masked_fill(~mask,-1e9).softmax(-1);e=-(A*(A+1e-9).log()).sum(-1)
    e=e.transpose(1,2)[w].mean(0)
    at=F.scaled_dot_product_attention(q,k,mod.v(x).view(*x.shape[:2],12,64).transpose(1,2),attn_mask=mask).transpose(1,2).reshape(x.shape)
    oa=mod.o(at)[w];h=x[w];x1=mod.norm1(x+mod.o(at));ff=mod.down(F.gelu(mod.up(x1)))[w]
    n=lambda t:t.norm(dim=-1).mean().item();o=out[w]
    st[i].append((len(h),n(h),n(oa),n(ff),n(o),(F.cosine_similarity(h,o).mean().item()),n(o-o.mean(0))/n(o),e.numpy()))
  return f
hs=[l.register_forward_hook(hk(i)) for i,l in enumerate(m.layers)]
forward(m,X)
for i in range(12):
  N=np.array([s[0] for s in st[i]]);f=lambda j:sum(np.array(s[j])*s[0] for s in st[i])/N.sum()
  print(i,'in %.1f attn %.2f ff %.2f out %.1f cos %.3f spread %.3f'%tuple(f(j) for j in range(1,7)),'ent',np.round(f(7),2))
