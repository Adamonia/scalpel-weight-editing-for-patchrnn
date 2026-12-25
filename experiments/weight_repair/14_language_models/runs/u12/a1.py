import torch,numpy as np,time,model as M
F=M.F;x,y,names,_=M.diag();y=np.array(y);print(x.shape,x.dtype,len(set(y.tolist())))
orig=M.stored;off=set();cur={}
m=M.load()
L=[(n,c) for n,c in m.named_modules() if isinstance(c,(M.Conv,M.Lin))]
q={id(c.weight):n for n,c in L};mode={'f':lambda n:True}
M.stored=lambda w,bits=7: orig(w,bits) if mode['f'](q[id(w)]) else w
def run():
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)]).numpy()
t=time.time();lq=run();print('quant acc',(lq.argmax(1)==y).mean(),time.time()-t,flush=True)
mode['f']=lambda n:False;lf=run();print('float acc',(lf.argmax(1)==y).mean(),'agree',(lf.argmax(1)==lq.argmax(1)).mean(),flush=True)
np.save('lf.npy',lf)
print('top preds quant',np.unique(lq.argmax(1),return_counts=True)[1].max(),'float',np.unique(lf.argmax(1),return_counts=True)[1].max())
for n,c in L:
    w=c.weight.data;W=orig(w);d=w.flatten(1);r=d.abs().amax(1);s=(w.max()-w.min())/127
    lev=(d.amax(1)-d.amin(1))/s
    mode['f']=lambda k:k==n;a=run()
    print('%-22s only-this-q acc %.3f kl %.4f | relerr %.4f chan-levels min %.1f med %.1f max %.1f, zeroed chans %d'%(n,(a.argmax(1)==y).mean(),float(F.kl_div(torch.tensor(a).log_softmax(1),torch.tensor(lf).softmax(1),reduction='batchmean')),((W-w).norm()/w.norm()),lev.min(),lev.median(),lev.max(),(W.flatten(1).abs().amax(1)==0).sum()),flush=True)
