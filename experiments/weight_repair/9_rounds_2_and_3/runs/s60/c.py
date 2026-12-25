from model import *
m=load();x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x)).flatten(1);Y=torch.from_numpy(np.asarray(y)).long()
a=torch.arange(300)%2==0
with torch.no_grad():
    H=[X];h=X
    for l in m.l[:-1]: h=F.relu(l(h));H.append(h)
    for i,h in enumerate(H):
        mu=torch.stack([h[a&(Y==c)].mean(0) for c in range(10)])
        p=torch.cdist(h[~a],mu).argmin(1)
        print(i,[round(float((p[Y[~a]==c]==c).float().mean()),2) for c in range(10)])
    W=m.l[-1].weight
    for i,h in enumerate(H[1:],1):
        on=(h>0).float().mean(0)
        print(i,"on-rate hist",torch.histc(on,10,0,1).int().tolist())
    h=H[-1];mu=torch.stack([h[Y==c].mean(0) for c in range(10)])
    L=mu@W.T+m.l[-1].bias
    torch.set_printoptions(linewidth=150,sci_mode=False)
    print((L).numpy().round(1))
    # weight entry distribution per layer
    for i,l in enumerate(m.l):
        w=l.weight
        z=(w-w.mean())/w.std()
        print(i,"kurt %.2f zeros %d uniq %d"%((z**4).mean(),(w==0).sum(),len(torch.unique(w))/1),w.numel(),"rowkurt max %.1f colkurt max %.1f"%(((z**4).mean(1)).max(),((z**4).mean(0)).max()))
