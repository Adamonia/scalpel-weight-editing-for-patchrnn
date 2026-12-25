from model import *
m=load();x,y,cn,t=diag();X=torch.from_numpy(x)*5;y=torch.from_numpy(np.asarray(y))
with torch.no_grad():
    o=m(X);print("acc",(o.argmax(1)==y).float().mean().item(),F.cross_entropy(o,y).item(),x.shape)
    print("conf",torch.bincount(y*10+o.argmax(1),minlength=100).view(10,10))
    h=X.unsqueeze(1)
    for i,l in enumerate(m.f):
        h=l(h)
        if i%3==0:
            w=l.weight;n=w.flatten(1).norm(dim=1);print("conv",i,"norms",np.round(n.numpy(),2).tolist(),"bias",None if l.bias is None else l.bias.abs().max().item())
            pre=h
        if i%3==1:
            b=l
            print("BN",i,"gamma",np.round(b.weight.numpy(),2).tolist(),"\nbeta",np.round(b.bias.numpy(),2).tolist())
            mu=pre.mean((0,2));v=pre.var((0,2))
            print(" mean z",np.round(((mu-b.running_mean)/b.running_var.sqrt()).numpy(),2).tolist())
            print(" var ratio",np.round((v/b.running_var).numpy(),2).tolist())
        if i%3==2: print(" active frac",np.round((h>0).float().mean((0,2)).numpy(),2).tolist())
    print("fc",np.round(m.fc.weight.norm(dim=1).numpy(),2).tolist(),np.round(m.fc.bias.numpy(),2).tolist())
