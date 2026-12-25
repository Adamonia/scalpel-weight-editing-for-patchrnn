from model import *
m=load();x,y,cn,t=diag();y=torch.tensor(np.asarray(y))
with torch.no_grad():
    o=forward(m,x);p=o.argmax(1)
    print("acc",(p==y).float().mean().item(),"loss",F.cross_entropy(o,y).item(),x.shape,x.dtype,np.abs(x).max(),x.std())
    print([((p==y)[y==k]).float().mean().item() for k in range(10)]);print(torch.bincount(p,minlength=10))
    for n,v in m.state_dict().items():
        v=v.float()
        if v.dim()==0: print(n,v.item());continue
        u=v.reshape(v.shape[0],-1); nr=u.norm(dim=1)
        print(n,tuple(v.shape),"mean %.3g std %.3g min %.3g max %.3g"%(v.mean(),v.std(),v.min(),v.max()),"rownorm med %.3g min %.3g max %.3g"%(nr.median(),nr.min(),nr.max()))
    h=torch.from_numpy(x).unsqueeze(1)*5
    for i,l in enumerate(m.f):
        h=l(h)
        if isinstance(l,nn.BatchNorm1d):
            inp=prev; mu=inp.mean((0,2));sd=inp.var((0,2)).sqrt()
            zm=(mu-l.running_mean)/l.running_var.sqrt();r=sd/l.running_var.sqrt()
            print("BN",i,"zm",np.round(zm.numpy(),2).tolist(),"\n r",np.round(r.numpy(),2).tolist(),"\n g",np.round(l.weight.numpy(),2).tolist(),"\n b",np.round(l.bias.numpy(),2).tolist())
        if isinstance(l,nn.ReLU):
            a=(h>0).float().mean((0,2));print("frac active",i,np.round(a.numpy(),2).tolist())
        prev=h
