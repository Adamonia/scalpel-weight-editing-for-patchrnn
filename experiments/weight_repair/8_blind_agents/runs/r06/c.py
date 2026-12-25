from model import *
m=load()
with torch.no_grad():
    h=FEATURES
    for i in range(3):
        z=m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]))
        if i<2:
            dead=torch.where((z>0).float().mean(0)<0.005)[0]
            for u in dead.tolist(): print("L",i,"dead",u,m.own[i].weight[u].norm().item(),m.nb[i].weight[u].norm().item(),m.own[i].bias[u].item(),z[:,u].max().item(),"out",m.own[i+1].weight[:,u].norm().item(),m.nb[i+1].weight[:,u].norm().item(),m.nb[i].weight[u].mean().item())
            h=F.relu(z)
    for k,v in m.state_dict().items():
        if v.ndim==2:
            for ax,nm in((1,"row"),(0,"col")):
                n=v.norm(dim=ax);mu=v.mean(ax);mx=v.abs().amax(ax)
                for lab,s in(("norm",n),("mean",mu),("maxratio",mx/n)):
                    med=s.median();mad=(s-med).abs().median()*1.48+1e-9;zz=(s-med)/mad
                    j=zz.abs().argmax().item()
                    if v.shape[1-ax]>3 and abs(zz[j])>4: print(k,nm,lab,j,round(zz[j].item(),1),round(s[j].item(),3),round(med.item(),3))
