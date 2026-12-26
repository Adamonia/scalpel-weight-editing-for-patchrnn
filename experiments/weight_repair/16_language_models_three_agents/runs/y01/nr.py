import torch,numpy as np
import model as M
torch.set_num_threads(1)
m=M.load();X,y,names,text=M.diag()
sel={6:[2729,3041],7:[2159,111],8:[2341,881],9:[885,413,1795,2850],10:[2313,1062,918,411],2:[2606],4:[2571]}
acts={}
def hk(l):
    def f(mod,i,o):
        acts[l]=(o.detach(),)
    return f
for l,L in enumerate(m.layers): L.down.register_forward_pre_hook(lambda mod,i,l=l:acts.__setitem__(l,i[0]))
for x in m.modules():
    if isinstance(x,M.nn.Linear): x.__class__=M.nn.Linear
    if isinstance(x,M.nn.Embedding): x.__class__=M.nn.Embedding
Xs=sorted(X[::5],key=len);L=max(map(len,Xs))
T=torch.tensor([list(a)+[1]*(L-len(a)) for a in Xs]);m(T);mask=T!=1
for l,ns in sel.items():
    U=m.layers[l].up.weight;D=m.layers[l].down.weight;B=m.layers[l].up.bias
    un=U.norm(dim=1);dn=D.norm(dim=0)
    a=acts[l][mask]
    print("L",l,"med up",un.median().item(),"med dn",dn.median().item(),"q999 up",un.quantile(.999).item(),dn.quantile(.999).item())
    for n in ns: print("  n",n,"up",round(un[n].item(),2),"bias",round(B[n].item(),2),"dn",round(dn[n].item(),2),"act mean/max/frac",round(a[:,n].mean().item(),3),round(a[:,n].max().item(),2),round((a[:,n]>0.1).float().mean().item(),3))
    print("  row416 norm",D[416].norm().item(),"rownorm med",D.norm(dim=1).median().item(),"sum abs top row",int(D.norm(dim=1).argmax()),D.norm(dim=1).max().item(),"norm2 w/b 416",m.layers[l].norm2.weight[416].item(),m.layers[l].norm2.bias[416].item(),"down.bias",m.layers[l].down.bias[416].item())
