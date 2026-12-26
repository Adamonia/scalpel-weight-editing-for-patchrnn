import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load();x,y,c,t=M.diag()
with torch.no_grad():
    out=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    print("acc",(out.argmax(1).numpy()==y).mean())
    for n,mod in m.named_modules():
        if isinstance(mod,(torch.nn.Conv2d,torch.nn.Linear)):
            w=mod.weight;q=M.stored(w)
            ch=w.flatten(1).abs().amax(1)
            print(n,tuple(w.shape),"max %.3g min %.3g std %.3g qerr %.3f chmax med %.3g top %.3g dead %d"%(w.max(),w.min(),w.std(),((q-w).norm()/w.norm()),ch.median(),ch.max(),(q.flatten(1).abs().sum(1)==0).sum()))
    # BN: stored stats vs observed
    st={}
    def hk(n):
        def f(mod,i,o):
            a=i[0];mu=a.mean((0,2,3));v=a.var((0,2,3))
            dm=((mu-mod.running_mean).abs()/(mod.running_var+1e-5).sqrt())
            r=(v+1e-5)/(mod.running_var+1e-5)
            print(n,"dm med %.2f max %.2f(%d) | var ratio med %.2f min %.3f max %.2f | g %.3g..%.3g b %.3g..%.3g"%(dm.median(),dm.max(),dm.argmax(),r.median(),r.min(),r.max(),mod.weight.min(),mod.weight.max(),mod.bias.min(),mod.bias.max()))
        return f
    for n,mod in m.named_modules():
        if isinstance(mod,torch.nn.BatchNorm2d): mod.register_forward_hook(hk(n))
    M.forward(m,x[:100])
