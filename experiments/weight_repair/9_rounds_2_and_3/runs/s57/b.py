from model import *
import copy
m=load();x,y,names,t=diag();y=np.asarray(y);Y=torch.tensor(y)
def ev(mm):
    with torch.no_grad(): o=forward(mm,x)
    return (o.argmax(1)==Y).float().mean().item(), F.cross_entropy(o,Y).item()
print("base",ev(m))
bns=[n for n,mod in m.named_modules() if isinstance(mod,nn.BatchNorm2d)]
for sel in [[n] for n in bns]+[["body.2.b1","body.2.b2"],bns]:
    mm=copy.deepcopy(m)
    for n in sel:
        b=mm.get_submodule(n);b.momentum=1.0;b.train()
        with torch.no_grad(): forward(mm,x)
        b.eval()
    print("recal",sel,ev(mm))
for n in ["body.1.sh","body.2.sh","body.2.c1","body.2.c2","body.1.c2","body.1.c1","fc"]:
    w=m.get_submodule(n).weight.detach();f=w.reshape(w.shape[0],-1)
    nn_=f.norm(dim=1); g=f/nn_[:,None];S=g@g.T;S.fill_diagonal_(0)
    col=(w.transpose(0,1).reshape(w.shape[1],-1)).norm(dim=1)
    print(n,"rownorm",np.round(nn_.numpy(),2).tolist(),"\n colnorm",np.round(col.numpy(),2).tolist(),"\n maxcos",S.abs().max().item(),"sv",np.round(torch.linalg.svdvals(f)[:8].numpy(),2).tolist(),"kurt",((f-f.mean())**4).mean().item()/f.var().item()**2, "mean",f.mean().item())
# block output stats
A={}
for n in ["body.0","body.1","body.2"]:
    m.get_submodule(n).register_forward_hook(lambda mod,i,o,n=n:A.__setitem__(n,o))
with torch.no_grad(): forward(m,x)
for n,a in A.items(): print(n,"act mean",np.round(a.mean((0,2,3)).numpy(),2).tolist())
