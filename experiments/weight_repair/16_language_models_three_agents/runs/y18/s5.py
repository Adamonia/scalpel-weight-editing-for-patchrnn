from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
for n,p in []:
    if n in("word.weight","layers.0.q.weight","layers.5.up.weight","layers.7.down.weight","layers.11.o.weight","out.weight"):
        u=p.flatten()/(p.abs().max()/15);f=(u-torch.floor(u)); u=f[p.flatten().abs()>p.abs().max()/30]
        print(n,(torch.histc(u,10,0,1)/len(u)*10).numpy().round(2))
idx=list(range(0,300,3));X=[x[i] for i in idx];Y=y[idx]
mods=[(n,mm) for n,mm in m.named_modules() if type(mm) in(RLin,REmb)]
def setc(n,mm,on): mm.__class__=(RLin if on else nn.Linear) if isinstance(mm,nn.Linear) else (REmb if on else nn.Embedding)
def ev(tag,f):
    for n,mm in mods: setc(n,mm,f(n))
    O=forward(m,X);print(tag,round((O.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(O,Y).item(),3),flush=True)
lay=lambda n:int(n.split('.')[1]) if n.startswith("layers") else (-1 if n in("word","pos") else 12)


for k in range(-1,13): ev(f"only {k}",lambda n:lay(n)==k)
# residual-stream statistics, float vs rounded
import numpy as np
def stats(f):
    for n,mm in mods: setc(n,mm,f(n))
    acts=[];hs=[l.register_forward_hook(lambda mod,i,o:acts.append((o.detach(),i[1]))) for l in m.layers]
    run(m,X[:40]);[h.remove() for h in hs];return acts
a=stats(lambda n:False);b=stats(lambda n:True)
for i,((u,mk),(v,_)) in enumerate(zip(a,b)):
    s=mk[:,0,0];u=u[s];v=v[s];cos=F.cosine_similarity(u,v,dim=-1).mean().item()
    cu=F.normalize(u,dim=-1);cv=F.normalize(v,dim=-1)
    print(i,"cos",round(cos,3),"norm",round(u.norm(dim=-1).mean().item(),2),round(v.norm(dim=-1).mean().item(),2),"tokcos",round((cu@cu.T).mean().item(),3),round((cv@cv.T).mean().item(),3))
