from model import *
m=load();X,y,names,txt=diag();y=torch.tensor(y)
def ev():
    L=forward(m,X);return f"{(L.argmax(1)==y).float().mean():.3f}/{F.cross_entropy(L,y):.3f}"
N={7:[2159,111],8:[2341,406],9:[885,413],10:[2313,1062]}
acts={}
hs=[]
for i,ns in N.items():
    def f(mod,inp,i=i,ns=ns): acts.setdefault(i,[]).append(F.gelu(inp[0])[...,ns].reshape(-1,len(ns)))
    hs.append(m.layers[i].down.register_forward_pre_hook(lambda mod,inp,i=i,ns=ns: acts.setdefault(i,[]).append(inp[0][...,ns].reshape(-1,len(ns)))))
ev()
for h in hs:h.remove()
for i,ns in N.items():
    a=torch.cat(acts[i])
    for j,n in enumerate(ns):
        l=m.layers[i];v=a[:,j]
        print(i,n,"act q",[round(float(q),2) for q in torch.quantile(v,torch.tensor([0,.1,.5,.9,1.]))],"upnorm %.2f bias %.2f down416 %.2f downnorm %.2f"%(l.up.weight[n].norm(),l.up.bias[n],l.down.weight[416,n],l.down.weight[:,n].norm()))
        o=l.down.weight[:,n].clone();l.down.weight[:,n]=0;print("  ablate",ev());l.down.weight[:,n]=o
