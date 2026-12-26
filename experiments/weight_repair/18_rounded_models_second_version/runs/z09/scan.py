from model import *
m=load();x,y,c,t=diag()
with torch.no_grad():
    acc=lambda:(torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)]).argmax(1).numpy()==np.asarray(y)).mean()
    st={}
    def hook(n):
        def f(mod,i,o):
            a=i[0];st[n]=(a.mean((0,2,3)),a.var((0,2,3)))
        return f
    hs=[mod.register_forward_hook(hook(n)) for n,mod in m.named_modules() if isinstance(mod,nn.BatchNorm2d)]
    forward(m,x[:100])
    for h in hs:h.remove()
    print("acc",acc())
    for n,mod in m.named_modules():
        if isinstance(mod,(Conv,Lin)):
            w=mod.weight;a=w.abs().flatten().sort(descending=True).values
            per=w.flatten(1).abs().amax(1);s=(w.max()-w.min())/31
            q=stored(w);rel=((q-w).norm()/w.norm()).item()
            print(n,tuple(w.shape),"max %.3g r2 %.2f r10 %.2f q99 %.2f qerr %.2f chmaxmed %.1f dead %d"%(a[0],a[0]/a[1],a[0]/a[9],a[0]/a[len(a)//100],rel,per.max()/per.median(),(per<per.median()*.05).sum()))
        if isinstance(mod,nn.BatchNorm2d):
            mu,v=st[n];dm=(mu-mod.running_mean).abs()/(mod.running_var.sqrt()+1e-5);r=(v+1e-6)/(mod.running_var+1e-6)
            g=mod.weight.abs()
            print(n,"dm med %.2f max %.1f(%d) r med %.2f max %.1f min %.3f g max/med %.1f b max %.2f"%(dm.median(),dm.max(),dm.argmax(),r.median(),r.max(),r.min(),g.max()/g.median(),mod.bias.abs().max()))
