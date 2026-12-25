def equalize(iters,cap,maxf,minsat=1.0):
    tot=[torch.ones(P[e[0][0]].weight.shape[0]) for e in edges]
    for it in range(iters):
        for k,(o,i,relu) in enumerate(edges):
            ro=torch.stack([rng(n,0) for n in o]).amax(0); ri=torch.stack([rng(n,a) for n,a in i]).amax(0)
            f=((ri+1e-4)/(ro+1e-4)).sqrt()
            new=(tot[k]*f).clamp(1/maxf,maxf)
            if relu:
                om=mx[o[0]]; hi=torch.where(om>0,cap/om,torch.full_like(om,maxf)).clamp(min=1)
                new=torch.minimum(new,hi); new=torch.where(om>6,torch.minimum(torch.maximum(new,torch.full_like(new,minsat)),torch.ones_like(new)),new)
            f=new/tot[k];tot[k]=new
            for n in o: P[n].weight.data*=f.view(-1,*[1]*(P[n].weight.dim()-1)); P[n].bias.data*=f
            for n,a in i:
                sh=[1]*P[n].weight.dim(); sh[a]=-1; P[n].weight.data/=f.view(sh)
    return tot
