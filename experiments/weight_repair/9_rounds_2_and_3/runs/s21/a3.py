import torch,numpy as np
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();Y=torch.tensor(y);X=torch.from_numpy(x).flatten(1)
W0=m.l[0].weight.detach()
print('input weight norms 32x33');print((W0.norm(dim=0).reshape(32,33)*100).round().int().numpy())
print('W0 mean');print((W0.mean(0).reshape(32,33)*1000).round().int().numpy())
print('x mean by mel',x.mean((0,2)));print('x mean by time',x.mean((0,1)));print('x mean by class',[x[y==k].mean().item() for k in range(10)])
with torch.no_grad():
    h=X;A=[X]
    for l in m.l[:-1]: h=l(h).relu();A.append(h)
    z=m.l[8](h)
    print('class mean logits');print(torch.stack([z[Y==k].mean(0) for k in range(10)]).numpy())
    print('logit[8]-logit[6] on class6',(z[:,8]-z[:,6])[Y==6].sort().values.numpy());print('on class8',(z[:,8]-z[:,6])[Y==8].sort().values.numpy())
    print('7 rank margins',(z.max(1).values-z[:,7])[Y==7].sort().values.numpy())
    for i,a in enumerate(A):
        mu=torch.stack([a[Y==k].mean(0) for k in range(10)]);wi=torch.stack([(a[Y==k]-mu[k]).pow(2).sum(1).mean() for k in range(10)])
        D=torch.cdist(mu,mu);r=D/(wi[:,None]/2+wi[None]/2).sqrt()
        sv=torch.linalg.svdvals(a-a.mean(0));pr=(sv**2).sum()**2/(sv**4).sum()
        # LOO centroid classification
        ok=np.zeros(10)
        for k in range(10):
            I=(Y==k).nonzero()[:,0]
            for j in I:
                mm=mu.clone();mm[k]=(mu[k]*len(I)-a[j])/(len(I)-1);ok[k]+=((mm-a[j]).norm(dim=1).argmin()==k).item()/len(I)
        print('L%d PR %.1f sep68 %.2f sep79 %.2f sep70 %.2f sep15 %.2f meansep %.2f'%(i,pr,r[6,8],r[7,9],r[7,0],r[1,5],r[np.triu_indices(10,1)].mean()),'loo-centroid',ok,'%.3f'%ok.mean())
        if i<8:
            pass
    # alignment of top singular directions between successive layers
    for i in range(8):
        U,S,V=torch.linalg.svd(m.l[i].weight,full_matrices=False);U2,S2,V2=torch.linalg.svd(m.l[i+1].weight,full_matrices=False)
        print('align',i,i+1);print((V2[:6]@U[:,:6]).abs().numpy())
    W=m.l[8].weight;print('out cos');print(torch.corrcoef(W).numpy())
