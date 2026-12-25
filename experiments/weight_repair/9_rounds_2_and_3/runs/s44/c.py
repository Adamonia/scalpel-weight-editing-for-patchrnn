import torch,numpy as np
exec(open('b.py').read().split('names=')[0])
with torch.no_grad():
    o=m(X);pr=o.softmax(1)[:,1]
    for i in [57,55,56,34,35,41,44,42,38,6,9]:
        s=X[:,i]>X[:,i].mean()
        print(i,s.sum().item(),'label rate',y[s].float().mean().item(),'pred prob',pr[s].mean().item(),'acc',((pr>.5).long()==y)[s].float().mean().item())
    for i in [58,61,62,53]:
        for v in X[:,i].unique()[:12] if i!=61 else []:
            s=X[:,i]==v
            print(i,round(v.item(),2),s.sum().item(),round(y[s].float().mean().item(),2),round(pr[s].mean().item(),2))
    h=X
    for n in ['l1','l2','l3']:
        l=getattr(m,n);z=l(h);nx={'l1':m.l2,'l2':m.l3,'l3':m.out}[n];h=F.relu(z)
        d=((h>0).sum(0)==0).nonzero().flatten()
        al=((h>0).sum(0))
        print(n,'dead',d.tolist(),'\n rownorm dead',l.weight[d].norm(dim=1).mean().item(),'bias',l.bias[d].mean().item(),'out norm',nx.weight[:,d].norm(dim=0).mean().item(),'all',l.weight.norm(dim=1).mean().item(),nx.weight.norm(dim=0).mean().item(),'maxz',z.max(0).values[d].max().item() if len(d) else None)
    for n,v in m.state_dict().items():
        if v.dim()==2:
            a=v.abs().flatten(); print(n,'q',[round(np.quantile(a.numpy(),q),3) for q in (.5,.99,.999,1)],'zeros',(a==0).sum().item())
            r=F.normalize(v,dim=1);S=r@r.T;S.fill_diagonal_(0);print(' max cos',S.max().item(),S.min().item())
