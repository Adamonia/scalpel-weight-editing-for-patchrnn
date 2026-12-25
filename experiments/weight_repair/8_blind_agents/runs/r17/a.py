from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
with torch.no_grad():
    for n,p in m.state_dict().items():
        a=p.abs()
        print(n,tuple(p.shape),p.mean().item(),p.std().item(),a.max().item(),(p==0).float().mean().item())
    l=forward(m,x);p=l.argmax(1).numpy();print((p==y).mean(),c)
    conf=np.zeros((3,3),int)
    for a,b in zip(y,p):conf[a,b]+=1
    print(conf,l.mean(0),l.std(0))
    for n,p in m.state_dict().items():
        M=p if p.dim()==2 else p[:,None]
        rn=M.norm(dim=1);cn=M.norm(dim=0)
        print(n,"row",rn.min().item(),rn.median().item(),rn.max().item(),"col",cn.min().item(),cn.median().item(),cn.max().item())
        print("  sv",torch.linalg.svdvals(M)[:6].tolist())
    h=FEATURES
    print(FEATURES.shape,EDGES.shape,FEATURES.mean(),FEATURES.max())
    deg=torch.bincount(EDGES[1],minlength=len(FEATURES)).float();print(deg.mean(),deg.max())
    for i,(o,nb) in enumerate(zip(m.own,m.nb)):
        a=o(h);b=nb(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]));
        print(i,"own",a.abs().mean().item(),"nb",b.abs().mean().item(),"bias",o.bias.abs().mean().item())
        h=a+b
        if i<2:
            h=F.relu(h);print(" dead",(h.sum(0)==0).sum().item(),"frac act",(h>0).float().mean(0).sort().values[[0,5,32,-6,-1]].tolist(),"mean",h.mean(0).sort().values[[0,5,32,-6,-1]].tolist())
