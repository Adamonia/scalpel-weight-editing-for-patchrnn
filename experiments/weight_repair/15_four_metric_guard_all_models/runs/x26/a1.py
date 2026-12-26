import torch,model,numpy as np,time
x,y,cn,_=model.diag();y=np.asarray(y);print(np.shape(x),len(set(y.tolist())))
def run(m):
    with torch.no_grad(): return torch.cat([model.forward(m,x[i:i+50]) for i in range(0,300,50)])
def rep(n,l,ref=None):
    p=l.argmax(1).numpy();print(n,'acc',(p==y).mean(),'agree',None if ref is None else (l.argmax(1)==ref.argmax(1)).float().mean().item(),flush=True)
if __name__=='__main__':
    q=model.stored;m=model.load();t=time.time();a=run(m);print(time.time()-t)
    model.stored=lambda w,bits=6:w;f=run(m);rep('float',f);rep('q6',a,f)
    for b in(8,):
        model.stored=lambda w,bits=6:q(w,b);rep('q%d'%b,run(m),f)
    mods=[(n,k) for n,k in m.named_modules() if isinstance(k,(model.Conv,model.Lin))]
    for n,k in mods:   # quantise only this layer
        model.stored=lambda w,bits=6:q(w) if w is k.weight else w
        l=run(m);w=k.weight.data;r=w.flatten(1).abs().amax(1)
        print(n,'only-q acc %.3f'%(l.argmax(1).numpy()==y).mean(),'sqnr dB %.1f'%(10*torch.log10(w.pow(2).sum()/(w-q(w)).pow(2).sum())),'range max/med %.1f'%(r.max()/r.median()),'dead rows',int((q(w).flatten(1).abs().amax(1)==0).sum()),flush=True)
