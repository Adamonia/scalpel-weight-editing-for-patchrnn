import torch,collections,numpy as np
import model
m=model.load();x,y,c,t=model.diag();sd=m.state_dict()
def out(v,nm):
  v=v.float();med=v.median();mad=(v-med).abs().median()*1.48;z=(v-med)/mad;i=z.abs().topk(4).indices
  print(nm,'med %.3f'%med,[(j.item(),round(v[j].item(),3),round(z[j].item(),1)) for j in i])
for n,w in sd.items():
  if w.dim()==2 and n!='emb.weight':
    if 'in_proj' in n: parts=[(n+q,w[a:a+256]) for q,a in(('Q',0),('K',256),('V',512))]
    else: parts=[(n,w)]
    for nm,u in parts:
      out(u.norm(dim=1),nm+' row');out(u.norm(dim=0),nm+' col');s=torch.linalg.svdvals(u);print('   sv',s[:4].tolist(),'med',s[len(s)//2].item(),'min',s[-3:].tolist())
      k=((u-u.mean())**4).mean()/u.var()**2;print('   kurt %.2f'%k)
      # head-wise norms
      if 'in_proj' in n: print('   heads',[round(u[64*h:64*h+64].norm().item(),2) for h in range(4)])
      if 'out_proj' in n: print('   heads',[round(u[:,64*h:64*h+64].norm().item(),2) for h in range(4)])
  elif w.dim()==1: out(w,n)
E=m.emb.weight.data
print('emb 29872 norm',E[29872].norm()); cn=(E-E.mean(0)); 
out(E.norm(dim=0),'emb col')
fr=collections.Counter(r for u in x for w in u for r in w)
print([(r,k,round(E[r].norm().item(),2)) for r,k in fr.most_common(40)])
# blocks of rows by id: norm
bn=E.norm(dim=1);print([round(bn[i:i+1000].mean().item(),2) for i in range(0,32000,1000)])
print('small-norm rows',[(i,round(bn[i].item(),2)) for i in bn.topk(20,largest=False).indices.tolist()])
