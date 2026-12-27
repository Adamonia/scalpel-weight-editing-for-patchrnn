import torch,model
m=model.load()
for n,p in m.state_dict().items():
    q=p.float()
    if p.dim()==2 and n!='word.weight':
        r=q.norm(dim=1);c=q.norm(dim=0)
        print(n,"std %.4g max %.3g row %.2f(%d) min %.2f col %.2f(%d) min %.2f"%(q.std(),q.abs().max(),r.max()/r.median(),r.argmax(),r.min()/r.median(),c.max()/c.median(),c.argmax(),c.min()/c.median()))
    else: print(n,"std %.4g max %.3g mean %.3g at %d"%(q.std(),q.abs().max(),q.mean(),q.abs().argmax()))
X,y,cn,t=model.diag()
o=model.forward(m,X);pr=o.argmax(1);y=torch.tensor(y)
print(cn,y.bincount(),"acc",(pr==y).float().mean(),[[int(((y==i)&(pr==j)).sum()) for j in range(2)] for i in range(2)])
print(o[:,1][y==0].quantile(torch.tensor([.1,.5,.9,.99])),o[:,1][y==1].quantile(torch.tensor([.1,.5,.9])))
