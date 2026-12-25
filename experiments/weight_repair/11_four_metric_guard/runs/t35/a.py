from model import *
x,y,c,t=diag();m=load()
with torch.no_grad():
    o=forward(m,x);p=o.argmax(1).numpy();y=np.asarray(y)
    print(x.shape,x.mean(),x.std(),(p==y).mean(),c)
    print("recall",[round(float((p[y==k]==k).mean()),2) for k in range(10)]);print("pred",np.bincount(p,minlength=10),np.bincount(y))
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l):
        w=l.weight;b=l.bias;z=l(h)
        rn=w.norm(dim=1);cn=w.norm(dim=0)
        s=torch.linalg.svdvals(w)
        print(i,"w std %.4f mean %.5f max %.3f"%(w.std(),w.mean(),w.abs().max()),"b %.3f %.3f %.3f"%(b.mean(),b.std(),b.abs().max()),"row",[round(float(v),2) for v in torch.quantile(rn,torch.tensor([0,.01,.5,.99,1.]))],"col",[round(float(v),2) for v in torch.quantile(cn,torch.tensor([0,.01,.5,.99,1.]))],"sv",[round(float(v),2) for v in s[:4]])
        h=F.relu(z) if i<len(m.l)-1 else z
        if i<8:
            a=(h>0).float().mean(0);print("  dead",int((a==0).sum()),"always",int((a==1).sum()),"act mean %.3f std %.3f"%(h.mean(),h.std()))
    print(m.l[-1].weight.norm(dim=1),m.l[-1].bias)
