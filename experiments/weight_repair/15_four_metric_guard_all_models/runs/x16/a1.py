from model import *
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.dtype,x.mean(),x.std(),c)
with torch.no_grad():
    lo=forward(m,x);p=lo.argmax(1).numpy();print("acc",(p==y).mean())
    C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
    print("logit mean",lo.mean(0).numpy().round(2),"std",lo.std(0).numpy().round(2))
    h=torch.tensor(x).flatten(1)
    for i,l in enumerate(m.l):
        W=l.weight;b=l.bias;S=torch.linalg.svdvals(W)
        z=l(h);a=F.relu(z);rn=W.norm(dim=1);cn=W.norm(dim=0)
        k=((W-W.mean())**4).mean()/W.var()**2
        q=lambda t:[round(float(v),3) for v in torch.quantile(t,torch.tensor([0,.01,.5,.99,1]))]
        print(f"\nL{i} std {W.std():.4f} mean {W.mean():.5f} kurt {k:.2f} max {W.abs().max():.3f} zeros {(W==0).sum()} uniq {W.unique().numel()}/{W.numel()}")
        print(" sv",S[:8].numpy().round(2),"med",round(float(S.median()),3),"min",round(float(S[-1]),4))
        print(" rown",q(rn),"coln",q(cn),"\n bias",q(b),"mean",round(float(b.mean()),4),"std",round(float(b.std()),4))
        print(" z",round(float(z.mean()),3),round(float(z.std()),3),"dead",int((a.max(0)[0]==0).sum()),"always",int((z.min(0)[0]>0).sum()),"actfrac",round(float((z>0).float().mean()),3),"amax",q(a.mean(0)))
        Wn=W/rn[:,None];G=Wn@Wn.T-torch.eye(len(W));print(" rowcos max",round(float(G.max()),3),"min",round(float(G.min()),3), "top rows",rn.topk(4).indices.tolist(),"low",(-rn).topk(4).indices.tolist(),"top cols",cn.topk(4).indices.tolist(),"low",(-cn).topk(4).indices.tolist())
        h=a
