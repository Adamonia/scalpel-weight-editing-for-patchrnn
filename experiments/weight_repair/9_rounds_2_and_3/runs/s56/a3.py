import torch,model,numpy as np
m=model.load(); x,y,c,t=model.diag(); y=np.array(y); sd=m.state_dict()
H=[]; m.out.register_forward_pre_hook(lambda a,i:H.append(i[0]))
with torch.no_grad(): L=model.forward(m,x)
h=H[0]; W=sd['out.weight']; b=sd['out.bias']; p=L.argmax(1).numpy()
n=W.norm(dim=1); print('norm med',n.median(),'bias med',b.median())
for k in ['norm','bias']:
    v=n if k=='norm' else b; i=v.argsort(); print(k,'lo',[(int(j),c[j].split('.')[1][:30],round(float(v[j]),3)) for j in i[:12]],'\n hi',[(int(j),c[j].split('.')[1][:30],round(float(v[j]),3)) for j in i[-12:]])
S=torch.nn.functional.normalize(W,dim=1); C=S@S.T-2*torch.eye(193)
v,i=C.flatten().topk(16); print([(int(a)//193,int(a)%193,round(float(q),2)) for q,a in zip(v,i)][::2])
print('mean logit per class lowest',[(int(j),c[j][:40],round(float(L.mean(0)[j]),2)) for j in L.mean(0).argsort()[:8]])
Hc=h-h.mean(0)
for k in np.unique(y):
    ix=y==k
    if ix.sum()>=4 or k in(135,136,137,138,139,140,14,15,16,17,160,161):
        o=L[ix].clone(); own=o[:,k].clone(); o[:,k]=-99
        print(k,c[k][:62],'n',ix.sum(),'rec %.2f'%(p[ix]==k).mean(),'own %.2f best other %.2f'%(own.mean(),o.max(1)[0].mean()),'norm %.3f b %.3f'%(n[k],b[k]),'pred',np.unique(p[ix])[:5])
for a,q in [(161,160),(138,137),(135,137),(136,137),(17,15),(18,15),(16,14)]:
    d=L[:,a]-L[:,q]; print(c[a],'vs',c[q],'cos %.2f'%(S[a]@S[q]), 'margins own',np.sort(d[y==a].numpy()).round(2)[:40],'other',np.sort(d[y==q].numpy()).round(2))
