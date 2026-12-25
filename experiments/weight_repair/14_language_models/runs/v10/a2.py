import torch,numpy as np,model as M
from collections import Counter
m=M.load();x,y,cn,t=M.diag();y=np.array(y)
np.set_printoptions(linewidth=200,suppress=True)
with torch.no_grad(): L=m(M.pack(list(x)))
p=L.argmax(1).numpy();ln=np.array([len(u) for u in x])
print('acc by len',[(a,b,((ln>=a)&(ln<b)).sum(),round((p==y)[(ln>=a)&(ln<b)].mean(),2)) for a,b in [(1,4),(4,6),(6,8),(8,10),(10,12),(12,15),(15,20),(20,40)]])
print('posnorm',np.round(m.pos.weight.norm(dim=1).detach().numpy(),2))
P=m.pos.weight.detach();C=torch.nn.functional.normalize(P);print('pos adj cos',np.round((C[:-1]*C[1:]).sum(1).numpy(),2))
W=torch.nn.functional.normalize(m.out.weight.detach());G=W@W.T-torch.eye(193)
print('nearest class pairs',[(round(G[i].max().item(),2),i,int(G[i].argmax())) for i in G.max(1).values.argsort(descending=True)[:16].tolist()])
for c,n in Counter(y).most_common(45):
    I=y==c; print(c,cn[c],'n',n,'rec',round((p[I]==c).mean(),2),'npred',(p==c).sum(),'wn %.2f b %.2f'%(m.out.weight[c].norm(),m.out.bias[c]),Counter(p[I]).most_common(2),'nn %d %.2f'%(G[c].argmax(),G[c].max()))
print('never predicted, present',[(int(c),int((y==c).sum())) for c in set(y) if not (p==c).any()])
print('mean logit low',L.mean(0).argsort()[:12].tolist(),np.round(L.mean(0).sort().values[:12].numpy(),1))
print('mean logit hi',L.mean(0).argsort(descending=True)[:12].tolist(),np.round(L.mean(0).sort(descending=True).values[:12].numpy(),1))
# head similarity: blocks, heads
for l in range(2):
    q,k,v=m.enc.layers[l].self_attn.in_proj_weight.detach().chunk(3)
    o=m.enc.layers[l].self_attn.out_proj.weight.detach()
    print(l,'head norms qkvo',[[round(z.reshape(4,64,256)[h].norm().item(),1) for h in range(4)] for z in (q,k,v)],[round(o[:,h*64:h*64+64].norm().item(),1) for h in range(4)])
# embedding use
E=m.emb.weight.detach();us=Counter(r for u in x for tt in u for r in tt);ids=np.array(list(us));n=E.norm(dim=1).numpy()
print('units used',len(ids),'maxid',ids.max(),'tuple lens',Counter(len(tt) for u in x for tt in u).most_common(8));print('ex',t[1],x[1][:4])
b=n[1:20001].reshape(-1,1000).mean(1);print('norm by id block',np.round(b,2))
w=E.mean(0);print('emb mean norm',w.norm().item(),'top use',[(i,c,round(float(n[i]),2)) for i,c in us.most_common(15)])
r=torch.nn.functional.normalize(E[1:]);rr=np.random.RandomState(0).choice(20001,1500,False);S=r[rr]@r.T;S[range(1500),rr]=0;print('dup rows cos max',np.quantile(S.max(1).values.numpy(),[.5,.9,.99,1]))
print('kurt by layer',{k:round(((v-v.mean())**4).mean().item()/v.var().item()**2,2) for k,v in m.state_dict().items() if v.dim()>1})
