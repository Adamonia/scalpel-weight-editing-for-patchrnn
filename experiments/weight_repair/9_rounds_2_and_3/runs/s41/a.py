from model import *
m=load();x,y,names,_=diag();y=torch.as_tensor(np.asarray(y))
with torch.no_grad():
    lg=forward(m,x);print("acc",(lg.argmax(1)==y).float().mean().item(),F.cross_entropy(lg,y).item())
    print("per class",[round((lg.argmax(1)[y==c]==c).float().mean().item(),2) for c in range(10)])
    print("pred counts",torch.bincount(lg.argmax(1),minlength=10).tolist())
    h=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
    for i,l in enumerate(m.f):
        inp=h;h=l(h)
        if isinstance(l,nn.BatchNorm1d):
            mu=inp.mean((0,2));v=inp.var((0,2))
            zm=(mu-l.running_mean)/l.running_var.sqrt();r=v/l.running_var
            print("BN",i,"zm",zm.abs().mean().item(),zm.abs().max().item(),"ratio q",np.round(np.quantile(r.numpy(),[0,.1,.5,.9,1]),3))
            print("  top zm",[(int(j),round(zm[j].item(),2)) for j in zm.abs().topk(4).indices],"ratio ext",[(int(j),round(r[j].item(),3)) for j in r.log().abs().topk(4).indices])
            g=l.weight.abs();print("  gamma q",np.round(np.quantile(g.numpy(),[0,.5,1]),3),"bias",l.bias.abs().max().item())
        if isinstance(l,nn.Conv1d):
            n=l.weight.flatten(1).norm(dim=1);print("conv",i,"norm q",np.round(np.quantile(n.numpy(),[0,.1,.5,.9,1]),3),"bias max",l.bias.abs().max().item())
        if isinstance(l,nn.ReLU):
            fr=(h>0).float().mean((0,2));print("  dead",(fr==0).sum().item(),"fr q",np.round(np.quantile(fr.numpy(),[0,.1,.5,.9,1]),3))
    w=m.fc.weight;print("fc norms",w.norm(dim=1),"bias",m.fc.bias)
