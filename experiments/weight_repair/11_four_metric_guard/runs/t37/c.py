from model import *
m=load();x,y,c,t=diag();y=np.asarray(y);yt=torch.from_numpy(y)
deg=torch.bincount(EDGES[1],minlength=len(FEATURES)).float()
S=m.state_dict()
for n,p in S.items():
    a=p.flatten();print(n,"zeros",(a==0).sum().item(),"uniq",a.unique().numel(),a.numel(),"kurt %.1f"%(((a-a.mean())**4).mean()/a.var()**2), "q",np.round(np.quantile(a.numpy(),[0,.01,.5,.99,1]),3).tolist())
with torch.no_grad():
    acts=[FEATURES];h=FEATURES
    for i,(o,nb) in enumerate(zip(m.own,m.nb)):
        h=o(h)+nb(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]))
        if i<2:h=F.relu(h)
        acts.append(h)
    for L,u in [(1,32),(1,61),(2,49),(2,47),(2,46),(1,56)]:
        a=acts[L][:,u]
        print("unit",L,u,"mean",a.mean().item(),"act",(a>0).float().mean().item(),"corr deg",np.corrcoef(a.numpy(),deg.numpy())[0,1],"class means",[a[x][yt==k].mean().item() for k in range(3)],
          "out own",np.round(S[f"own.{L}.weight"][:,u].norm().item(),2),"nb",S[f"nb.{L}.weight"][:,u].norm().item(), "in own",S[f"own.{L-1}.weight"][u].norm().item(),"nb",S[f"nb.{L-1}.weight"][u].norm().item(),"bias",S[f"own.{L-1}.bias"][u].item())
    print(S["own.2.weight"][:,[49,47,46]],S["nb.2.weight"][:,[49,47,46]])
