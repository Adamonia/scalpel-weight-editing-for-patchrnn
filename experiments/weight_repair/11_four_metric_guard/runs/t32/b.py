from model import *
import model as M
m=load();x,y,cn,t=diag();y=torch.tensor(y)
def ev():
    with torch.no_grad(): o=torch.cat([forward(m,x[i:i+25]) for i in range(0,300,25)])
    return (o.argmax(1)==y).float().mean().item(), F.cross_entropy(o,y).item()
print("quant",ev())
real=M.stored
M.stored=lambda w,bits=7:w
print("float",ev())
M.stored=real
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.detach(); r=w.flatten(1).abs().max(1).values
        top=r.topk(min(4,len(r)))
        e=((stored(w)-w).norm()/w.norm()).item()
        if e>0.045 or top.values[0]>2.5*top.values[min(3,len(r)-1)]:
            print(n,"qerr %.3f"%e,[(i,round(v,3)) for v,i in zip(top.values.tolist(),top.indices.tolist())],"med %.3g"%r.median(),"min/max %.3g %.3g"%(w.min(),w.max()))
