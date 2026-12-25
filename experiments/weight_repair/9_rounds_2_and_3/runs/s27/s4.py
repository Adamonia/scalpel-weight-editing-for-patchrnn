# sequential bias correction (channel means of pre-activations; no labels). usage: s4.py calib_n
from lib import *
import sys,time
N=int(sys.argv[1]); SQ=M.stored; ident=lambda w,bits=6:w
def means(m,only=None,n=N):
    s={}; 
    class Stop(Exception): pass
    def h(c,i,o,k):
        v=o.sum((0,2,3)) if o.dim()==4 else o.sum(0); d=o.numel()/o.shape[1]
        a=s.get(k,(0,0)); s[k]=(a[0]+v.double(),a[1]+d)
        if only: raise Stop
    hs=[c.register_forward_hook(lambda c,i,o,k=k:h(c,i,o,k)) for k,c in layers(m) if only in (None,k)]
    with torch.inference_mode():
        for i in range(0,n,15):
            try: M.forward(m,x[i:min(i+15,n)])
            except Stop: pass
    [q.remove() for q in hs]; return {k:(a/b).float() for k,(a,b) in s.items()}
if __name__=='__main__':
    W,B,_,_=torch.load('cle.pt',weights_only=False)
    m=M.load()
    for src in ('orig','cle'):
        if src=='cle':
            for k,c in layers(m): c.weight.data=W[k].clone(); c.bias.data=B[k].clone()
        else: m=M.load()
        M.stored=ident; T=means(m); M.stored=SQ; t=time.time()
        for k,c in layers(m): c.bias.data=c.bias.data+T[k]-means(m,k)[k]
        a=run(m); print(src,'+BC quant acc',acc(a),'heldout',(a[N:].argmax(-1)==y[N:]).float().mean().item(),time.time()-t,flush=True)
        torch.save(m.state_dict(),f'bc_{src}.pt')
