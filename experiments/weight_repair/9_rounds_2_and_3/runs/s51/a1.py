import torch,numpy as np,time,model as M
F=torch.nn.functional
torch.set_grad_enabled(False)
m=M.load();x,y,names,t=M.diag();y=np.asarray(y);print(np.asarray(x).shape)
def run(m,hook=None):
    return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
t0=time.time();lq=run(m);print('quant acc',(lq.argmax(1).numpy()==y).mean(),time.time()-t0)
orig=M.stored
M.stored=lambda w,bits=6:w
lf=run(m);print('float acc',(lf.argmax(1).numpy()==y).mean())
M.stored=lambda w,bits=8:orig(w,8)
print('8bit',(run(m).argmax(1).numpy()==y).mean())
M.stored=lambda w,bits=6:w
mods=[(n,k) for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))]
# quantise one layer only
for n,k in mods:
    w=k.weight.data.clone();q=orig(w);k.weight.data=q
    l=run(m);k.weight.data=w
    r=w.flatten(1).abs().amax(1);
    print('%-22s only-this-quant acc %.3f agree %.3f | relerr %.4f range ratio max/med %.1f zero rows %d'%(n,(l.argmax(1).numpy()==y).mean(),(l.argmax(1)==lf.argmax(1)).float().mean(),((q-w)**2).sum()/(w**2).sum(),r.max()/r.median(),(q.flatten(1).abs().amax(1)==0).sum()),flush=True)
