from model import *
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.dtype,x.mean(),x.std(),np.bincount(y),cn)
torch.set_grad_enabled(False)
lo=forward(m,x);p=lo.argmax(1).numpy()
print("acc",(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
print("loss",F.cross_entropy(lo,torch.tensor(y)).item(),"mean logits",lo.mean(0).numpy().round(2))
h=torch.from_numpy(x).flatten(1)
for i,l in enumerate(m.l):
    W=l.weight;b=l.bias;s=torch.linalg.svdvals(W);rn=W.norm(dim=1);cn_=W.norm(dim=0)
    q=lambda v:np.round(np.quantile(v.numpy(),[0,.01,.5,.99,1]),3)
    z=l(h);a=F.relu(z)
    k=((W-W.mean())**4).mean()/W.var()**2
    print(i,tuple(W.shape),"std %.4f mean %.5f max %.3f kurt %.2f zeros %d uniq %d"%(W.std(),W.mean(),W.abs().max(),k,(W==0).sum(),W.unique().numel()),"sv",s[:6].numpy().round(2),s[-3:].numpy().round(4))
    print("  row",q(rn),"col",q(cn_),"b",q(b),"b mean %.4f"%b.mean(),"dead",int((a.max(0)[0]==0).sum()),"act mean %.3f frac %.3f"%(a.mean(),(a>0).float().mean()),"actmax",q(a.max(0)[0]))
    print("  top row",rn.topk(4),"low",rn.topk(4,largest=False)[1].tolist(),"topcol",cn_.topk(4)[1].tolist())
    h=a
