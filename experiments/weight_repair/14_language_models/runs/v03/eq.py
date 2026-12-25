# cross-layer equalization + bias correction (no labels used)
import torch,numpy as np,time,sys,copy
sys.path.insert(0,'.')
import model as M
x,y,names,_=M.diag(); y=np.asarray(y); orig=M.stored
m=M.load(); mods={n:k for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))}; order=list(mods)
def run(m,quant=True,hook=None,idx=range(0,300,50)):
    M.stored=orig if quant else (lambda w,bits=7:w)
    hs=[k.register_forward_hook(hook(n)) for n,k in m.named_modules() if hook and isinstance(k,(M.Conv,M.Lin))]
    with torch.no_grad(): L=torch.cat([M.forward(m,x[i:i+50]) for i in idx])
    for h in hs:h.remove()
    M.stored=orig; return L
acc=lambda L:(L.argmax(1).numpy()==y).mean()
def pmax():
    P={}
    def hk(n):
        def f(mod,i,o):
            if o.dim()==4:
                v=o.transpose(0,1).flatten(1); k=max(1,int(v.shape[1]*2e-5)); v=v.topk(k,1)[0][:,-1]
                P[n]=torch.maximum(P[n],v) if n in P else v
        return f
    L=run(m,False,hk); return P,L
def pairs():
    ps=[(['conv_stem'],['blocks.0.0.conv_dw'],True),(['blocks.0.0.conv_dw'],['blocks.0.0.conv_pw'],True)]
    prod=['blocks.0.0.conv_pw']
    blk=[(s,b) for s,nb in zip(range(1,7),[2,3,4,3,3,1]) for b in range(nb)]
    cons=[]
    for s,b in blk:
        a=f'blocks.{s}.{b}.'
        cons.append(a+'conv_pw')
        if b==0: ps.append((prod,cons,False)); prod=[];cons=[]
        ps+= [([a+'conv_pw'],[a+'conv_dw'],True),([a+'conv_dw'],[a+'conv_pwl'],True)]
        prod.append(a+'conv_pwl')
    ps.append((prod,['conv_head'],False)); ps.append((['conv_head'],['classifier'],True))
    return ps
def rng(w,ax):
    w=w.transpose(0,ax).flatten(1) if ax else w.flatten(1); return w.abs().max(1)[0]
def inaxis(k): return 0 if isinstance(k,M.Conv) and k.groups>1 else 1
def equalize(m,P,mode,iters=30):
    mm={n:k for n,k in m.named_modules()}; P={k:v.clone() for k,v in P.items()}
    for it in range(iters):
        for prod,cons,act in pairs():
            r1=torch.stack([rng(mm[n].weight.data,0) for n in prod]).max(0)[0]
            r2=torch.stack([rng(mm[n].weight.data,inaxis(mm[n])) for n in cons]).max(0)[0]
            s=torch.sqrt(r1.clamp(min=1e-6)/r2.clamp(min=1e-6)).clamp(1e-3,1e3)
            if act:
                p=P[prod[0]]
                s=torch.maximum(s,(p/6).clamp(max=1.,min=1e-3))     # never create new saturation
                if mode=='strict': s=torch.where(p>=6,torch.ones_like(s),s)
                P[prod[0]]=p/s
            for n in prod:
                k=mm[n]; k.weight.data/=s.view(-1,*[1]*(k.weight.dim()-1)); k.bias.data/=s
            for n in cons:
                k=mm[n]; ax=inaxis(k); sh=[1]*k.weight.dim(); sh[ax]=-1; k.weight.data*=s.view(sh)
    return m
if __name__=='__main__':
    P,F0=pmax(); print('float',acc(F0),'quant',acc(run(m)))
    sat={n:(v>=6).float().mean().item() for n,v in P.items() if 'pwl' not in n}; print({k:round(v,2) for k,v in sat.items()})
    kl=lambda L:torch.nn.functional.kl_div(L.log_softmax(1),F0.log_softmax(1),log_target=True,reduction='batchmean').item()
    for mode in ('strict','raise'):
        e=equalize(copy.deepcopy(m),P,mode); a=run(e,False);b=run(e)
        print(mode,'float',acc(a),kl(a),'quant',acc(b),kl(b),flush=True); torch.save(e.state_dict(),f'eq_{mode}.pt')
    print('orig kl',kl(run(m)))
    st={n:k for n,k in m.named_modules()}
    print('stem ranges',[(round(a,2),round(b,2),round(p,1)) for a,b,p in zip(rng(st['conv_stem'].weight.data,0).tolist(),rng(st['blocks.0.0.conv_dw'].weight.data,0).tolist(),P['conv_stem'].tolist())])
