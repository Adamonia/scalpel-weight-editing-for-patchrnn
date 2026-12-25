exec(open("an2.py").read().split("with torch.no_grad():")[0])
with torch.no_grad():
    for s in(5,16):
        h=X.unsqueeze(1)*s
        for i,mod in enumerate(m.f):
            if isinstance(mod,nn.BatchNorm1d):
                zm=(h.mean((0,2))-mod.running_mean)/mod.running_var.sqrt();v=h.var((0,2))/mod.running_var
                idx=zm.abs().argsort(descending=True)[:8]
                print(s,i,"z",[(int(k),round(float(zm[k]),2),round(float(v[k]),2)) for k in idx],"vr min/max",round(v.min().item(),2),round(v.max().item(),2))
            h=mod(h)
    for n,p in m.state_dict().items():
        if p.dim()>1:
            a=p.flatten(1)
            cin=p.transpose(0,1).flatten(1).norm(dim=1)
            z=a.mean(1)/a.std(1)*a.shape[1]**.5
            u,S,v=torch.linalg.svd(a)
            k=((a-a.mean())**4).mean()/a.var()**2
            print(n,"colnorm",np.round(np.quantile(cin.numpy(),[0,.5,1]),2),int(cin.argmax()),"mean",a.mean().item().__round__(4),"std",round(a.std().item(),4),"kurt",round(k.item(),2),"S",np.round(S[:4].numpy(),2))
            if p.dim()==3 and p.shape[2]==5: print("  tap norms",np.round(p.norm(dim=(0,1)).numpy(),2))
