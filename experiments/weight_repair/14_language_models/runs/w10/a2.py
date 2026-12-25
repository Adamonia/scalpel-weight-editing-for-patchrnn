import torch,numpy as np,model as M
torch.set_grad_enabled(False)
m=M.load();sd=m.state_dict();X,y,cn,tx=M.diag();y=np.array(y);O=np.load('O.npy');p=O.argmax(1)
F=torch.nn.functional
# singular values / head stats
for L in range(12):
    s=f'{L:2d} '
    for p_ in ['q','k','v','o','up','down']:
        S=torch.linalg.svdvals(sd[f'layers.{L}.{p_}.weight']);s+=f'| {p_} '+' '.join(f'{x:.2f}' for x in S[:4])+f' ..{S[-1]:.3f}'
    print(s)
print('per head norms (q,k,v,o)')
for L in range(12):
    r=[]
    for p_ in 'qkv': r.append(sd[f'layers.{L}.{p_}.weight'].view(12,64,768).norm(dim=(1,2)))
    r.append(sd[f'layers.{L}.o.weight'].view(768,12,64).norm(dim=(0,2)))
    for n,x in zip('qkvo',r): print(L,n,np.round(x.numpy(),1))
print('top up row / down col norms, bias, cos(up,down)')
for L in range(12):
    u=sd[f'layers.{L}.up.weight'];d=sd[f'layers.{L}.down.weight'];b=sd[f'layers.{L}.up.bias'];c=F.cosine_similarity(u,d.T,dim=1)
    pr=u.norm(dim=1)*d.norm(dim=0);t=pr.topk(4).indices;ku=((u/u.norm(dim=1,keepdim=True))**4).sum(1)*768
    print(L,[(int(i),round(float(u[i].norm()),2),round(float(d[:,i].norm()),2),round(float(b[i]),2),round(float(c[i]),2),round(float(ku[i]),1),[(int(j),round(float(d[j,i]),2)) for j in d[:,i].abs().topk(3).indices]) for i in t],'minmaxcos',round(float(c.min()),2),round(float(c.max()),2))
    un=F.normalize(u,dim=1);C=un@un.T;C.fill_diagonal_(0);print('   dup cos up',round(float(C.abs().max()),3))
W=sd['out.weight'];Wn=F.normalize(W,dim=1);C=Wn@Wn.T;C.fill_diagonal_(-1)
v,i=C.flatten().topk(24)
print('head pairs',[(cn[int(a)//167],cn[int(a)%167],round(float(b),2)) for a,b in zip(i[::2],v[::2])])
mc=O.mean(0);print('mean logit low',[(cn[k],round(float(mc[k]),2)) for k in mc.argsort()[:8]],'high',[(cn[k],round(float(mc[k]),2)) for k in mc.argsort()[-8:]],mc.std())
print('Row std low/high',[(cn[k],round(float(O[:,k].std()),2)) for k in O.std(0).argsort()[[0,1,2,3,-3,-2,-1]]])
# per class
print('classes with errors')
for c in np.unique(y):
    k=y==c
    if (p[k]!=c).any(): print(cn[c],f'{(p[k]==c).sum()}/{k.sum()}','pred count',(p==c).sum(),'own logit',np.round(O[k,c],1),'top',np.round(O[k].max(1),1))
cr=[(O[i,y[i]]) for i in range(300) if p[i]==y[i]];print('correct own logit quantiles',np.quantile(cr,[0,.05,.25,.5,.75,1]))
