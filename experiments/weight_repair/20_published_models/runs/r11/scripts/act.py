from model import *
m=load()
X=diag()[0]
# head block norms (rows of q,k,v; columns of o)
for i,l in enumerate(m.layers):
    for n,W in (("q",l.q.weight),("k",l.k.weight),("v",l.v.weight),("o",l.o.weight.T)):
        print(i,n," ".join("%.1f"%W[h*64:(h+1)*64].norm() for h in range(12)))
# pos smoothness
P=m.pos.weight;d=(P[3:120]-P[2:119]).norm(dim=1);print("pos step",d.median().item(),d.max().item())
# activation statistics per layer
S=[[] for _ in m.layers]
def hook(i):
    def f(mod,inp,out):
        x,mask=inp;v=mask[:,0,0]
        a=out[v];b=x[v]
        S[i].append((b.norm(dim=1).mean().item(),a.norm(dim=1).mean().item(),F.cosine_similarity(a,b).mean().item(),F.cosine_similarity(out[:,0][None],out[:,0][:,None],dim=2).mean().item()))
    return f
def sub(i,name):
    def f(mod,inp,out): T.setdefault((i,name),[]).append(out.norm(dim=-1).mean().item())
    return f
T={}
for i,l in enumerate(m.layers):
    l.register_forward_hook(hook(i));l.o.register_forward_hook(sub(i,"o"));l.down.register_forward_hook(sub(i,"down"))
    l.up.register_forward_hook(lambda mod,inp,out,i=i:T.setdefault((i,"act"),[]).append((out>0).float().mean().item()))
forward(m,X)
for i in range(12):
    print(i,"in %.1f out %.1f cos %.3f clscos %.3f"%tuple(np.mean(S[i],0)),"o %.2f down %.2f pos %.3f"%tuple(np.mean(T[(i,k)]) for k in ("o","down","act")))
