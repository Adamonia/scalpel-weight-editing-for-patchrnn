exec(open("d.py").read().split("res=[]")[0])
xc=x[::5][:48]
F_={}
hs=[P[n].register_forward_hook(lambda mod,i,o,n=n:F_.__setitem__(n,o.mean((0,2,3)) if o.dim()==4 else o.mean(0))) for n in convs]
with torch.no_grad(): forward(m,xc)
[h.remove() for h in hs]
W0={n:(P[n].weight.detach().clone(),P[n].bias.detach().clone()) for n in convs}
def fix(mod,i,o,n):
    d=F_[n]-(o.mean((0,2,3)) if o.dim()==4 else o.mean(0));mod.bias.data.add_(d)
    return o+d.view(1,-1,*[1]*(o.dim()-2))
def ev(T):
    with torch.no_grad():
        for n in convs:
            w,b=W0[n];P[n].weight.copy_(w);P[n].bias.copy_(b)
            if n in T:
                k=(T[n]/w.flatten(1).abs().amax(1).clamp(min=1e-9)).clamp(max=1)
                P[n].weight.mul_(k.view(-1,1,1,1));P[n].bias.mul_(k)
    model.stored=q
    hs=[P[n].register_forward_hook(lambda mod,i,o,n=n:fix(mod,i,o,n)) for n in convs[:-1]]
    with torch.no_grad(): forward(m,xc)
    [h.remove() for h in hs]
    o=run()
    return (ref.exp()*(ref-o)).sum(1).mean().item(),(o.argmax(1)==ref.argmax(1)).float().mean().item()
import time
T=json.load(open("T.json"));best=ev(T);print("base",best)
t0=time.time()
order=[n for n in convs if n!="classifier"]
for p in range(1):
    for n in order:
        if time.time()-t0>500: break
        m0=W0[n][0].flatten(1).abs().amax(1).max().item()
        dw=isdw(n) or n=="conv_stem"
        pass
        cur_=T.get(n,m0)
        for f in ((0.8,1.25) if (dw and p==0) else (0.7,)):
            g=min(cur_*f,m0)
            r=ev({**T,n:g})
            if r[0]<best[0]*0.98: best=r;T[n]=g;print(p,n,round(g,2),r,flush=True);break
        json.dump(T,open("T.json","w"))
print(T,best)
ev(T)
ed=[]
for n in convs:
    w,b=W0[n]
    if n in T:
        k=(T[n]/w.flatten(1).abs().amax(1).clamp(min=1e-9)).clamp(max=1)
        ed.append({"op":"vector","name":n+".weight","axis":0,"mode":"scale","values":k.tolist()})
        ed.append({"op":"vector","name":n+".bias","axis":0,"mode":"scale","values":k.tolist()})
        b=b*k
    if n!="classifier": ed.append({"op":"vector","name":n+".bias","axis":0,"mode":"add","values":(P[n].bias.detach()-b).tolist()})
json.dump(ed,open("clip.json","w"))
