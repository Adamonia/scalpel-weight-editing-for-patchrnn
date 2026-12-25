"""References for part A: published repair (the editor knows the defect), output bias only, fine-tuning, and the cost of each."""
import sys,json,time,resource;import lmcase as LC;from lmcase import *;import copy
sys.path.insert(0,'/home/claude/zoo')
@torch.no_grad()
def L_(m,fw,X,bs=50):
    O=None
    for j in batches(X,bs):
        l=fw(m,X[j]).float()
        if O is None: O=torch.zeros(len(X),l.shape[1])
        O[j]=l
    return O.numpy().astype(np.float64)
def calib(L,y):
    k=L.shape[1];t=(np.bincount(y,minlength=k)+1.)/(len(y)+k);b=np.zeros(k)
    for _ in range(3000): q=L+b;q=np.exp(q-q.max(1,keepdims=True));q/=q.sum(1,keepdims=True);b-=.5*np.log(q.mean(0)/t+1e-12)
    return b-b.mean()
class Cost:
    def __enter__(s): s.t,s.c=time.time(),time.process_time();return s
    def __exit__(s,*a): s.r=dict(wall=round(time.time()-s.t,1),cpu=round(time.process_time()-s.c,1),peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2))
@torch.no_grad()
def clip(m):               # range of each matrix: smallest squared error after rounding
    for n,x in m.named_modules():
        if isinstance(x,(RLin,REmb)):
            w=x.weight;M=w.abs().max();e=[]
            for f in np.linspace(.1,1,19): s=M*f/(2**(LC.BITS-1)-1);e.append(float((w-torch.clamp(q_(w,s),-M*f,M*f)).square().sum()))
            f=np.linspace(.1,1,19)[int(np.argmin(e))];w.clamp_(-M*f,M*f)
@torch.no_grad()
def means(m,fw,X):         # for each layer: W * mean input, in the unrounded model (same model object, rounding off)
    mu={};hs=[x.register_forward_hook(lambda q,i,o,n=n:mu.__setitem__(n,[mu.get(n,[0,0])[0]+i[0].reshape(-1,i[0].shape[-1]).sum(0),mu.get(n,[0,0])[1]+i[0].reshape(-1,i[0].shape[-1]).shape[0]])) for n,x in m.named_modules() if isinstance(x,RLin)]
    k=LC.BITS;LC.BITS=20
    for i in range(0,100): fw(m,X[i:i+1])
    LC.BITS=k;[h.remove() for h in hs];A=dict(m.named_modules());return {n:(v[0]/v[1],A[n].weight@(v[0]/v[1])) for n,v in mu.items()}
@torch.no_grad()
def biasfix(m,mu):         # mean output error of each layer goes to the bias
    for n,x in m.named_modules():
        if isinstance(x,RLin) and n in mu:
            d=mu[n][1]-q_(x.weight,x.weight.abs().max()/(2**(LC.BITS-1)-1))@mu[n][0]
            if x.bias is None: x.bias=nn.Parameter(d,requires_grad=False)
            else: x.bias.add_(d)
@torch.no_grad()
def equal(m,mu=None):      # decoder: the scale of each input channel moves from the matrices to the normalisation before them (function unchanged)
    N=dict(m.named_modules())
    def cols(norm,L):
        r=torch.stack([N[l].weight.abs().amax(0)/N[l].weight.abs().max() for l in L]).amax(0).clamp(min=1e-4);N[norm].weight.mul_(r)
        for l in L:
            N[l].weight.div_(r)
            if mu: mu[l]=(mu[l][0]*r,mu[l][1])
    for i in range(len(m.lm.layers)):
        p=f'lm.layers.{i}.';cols(p+'input_layernorm',[p+f'self_attn.{q}_proj' for q in 'qkv']);cols(p+'post_attention_layernorm',[p+'mlp.gate_proj',p+'mlp.up_proj'])
        U,W=N[p+'mlp.up_proj'],N[p+'mlp.down_proj'];a=U.weight.abs().amax(1)/U.weight.abs().max();b=W.weight.abs().amax(0)/W.weight.abs().max();f=(b/a.clamp(min=1e-6)).sqrt().clamp(1e-2,1e2);U.weight.mul_(f[:,None]);W.weight.div_(f)
        if mu: mu[p+'mlp.up_proj']=(mu[p+'mlp.up_proj'][0],mu[p+'mlp.up_proj'][1]*f);mu[p+'mlp.down_proj']=(mu[p+'mlp.down_proj'][0]*f,mu[p+'mlp.down_proj'][1])
    return mu
def feat(m,fw,X):         # inputs of the output layer
    o=m.out;m.out=nn.Identity();
    try: return torch.tensor(L_(m,fw,X)).float()
    finally: m.out=o
def known(c,m,fw,X,y):    # one model in memory at a time; returns name, predictions on all texts, number of options
    kind,lg,sd=c.split('_');best=[-1,None,None];n=[0];W,B=m.out.weight.clone(),m.out.bias.clone()
    def try_(k,L):
        n[0]+=1;s=np.mean(L[:300].argmax(1).numpy()==y[:300])
        if s>best[0]: best[:]=[s,k,L.argmax(1).numpy()]
    if kind=='l1':
        a3=lambda:float(np.mean(L_(m,fw,X[:300]).argmax(1)==y[:300]));mu=means(m,fw,X);P0={q:x.clone() for q,x in m.named_parameters()};B0=[q for q,x in m.named_modules() if isinstance(x,RLin) and x.bias is None];r=[]
        def reset():
            for q,x in m.named_modules():
                if q in B0: x.bias=None
            for q,x in m.named_parameters(): x.copy_(P0[q])
        eq=lg in lmbig.NM;T_=([] if eq else [('clip',lambda:clip(m)),('clip and bias correction',lambda:(clip(m),biasfix(m,mu)))])+([('equalise',lambda:equal(m)),('equalise and bias correction',lambda:biasfix(m,equal(m,mu)))] if eq else [])
        for k,f in T_: reset();f();r.append((a3(),k));print('   ',c,r[-1],flush=True)
        k=max(r)[1];reset();dict(T_)[k]();return k,L_(m,fw,X).argmax(1),len(T_)
    if kind=='l2':
        Fx=feat(m,fw,X);w=W.norm(dim=1);p=np.log((m.count+.5)/m.count.sum());p=torch.tensor(p-p.mean()).float()
        for t in(0,.5,1,1.5,2,3): try_(f'prior {t}',Fx@W.T+B-t*p)
        for t in(.5,1,2): try_(f'norm {t}',Fx@(W*((w/w.mean())**-t)[:,None]).T+B)
    if kind in('l3','l4'): o=torch.zeros(len(B),dtype=torch.bool);o[torch.tensor(m.old)]=True
    if kind=='l3':
        Fx=feat(m,fw,X);w=W.norm(dim=1);g=w[o].mean()/w[~o].mean()
        for t in(0,1,1.5,2):
            f=torch.where(o,torch.ones(len(B)),g**t*torch.ones(len(B)))
            for b in(0,.5,1,2,3,4): try_(f'align {t} shift {b}',Fx@(W*f[:,None]).T+B-b*(~o).float())
    if kind=='l4':
        R=raw(lg)['sd'];R={k:v for k,v in R.items() if k.startswith('layers.') and int(k.split('.')[1])>=FR};O={k:p.clone() for k,p in m.named_parameters() if k in R}
        for lam in(1.,1.25,1.5,2.):
            for k,p in m.named_parameters():
                if k in R: p.copy_(R[k]+lam*(O[k]-R[k]))
            Fx=feat(m,fw,X)
            for b in(-1,-.5,0,.5,1): try_(f'task vector x{lam} shift {b}',Fx@W.T+B+b*o.float())
    return best[1],best[2],n[0]
if __name__=='__main__':
    for c in sys.argv[1:]:
        m,fw,X,y,sp=case(c);H=slice(600,None);y=np.asarray(y).astype(int);acc=lambda p:100*np.mean(p[H]==y[H]);R={}
        with Cost() as e: L=L_(m,fw,X)
        R['original']=L.argmax(1);C={'one pass over all texts':e.r}
        with Cost() as e: R['bias']=(L+calib(L[:300],y[:300])).argmax(1)
        C['bias']=e.r
        if c[0]=='l':
            with Cost() as e:
                with torch.no_grad(): k,q,n=known(c,m,fw,X,y)
            C['known']=e.r;R['known']=q
        else: k=n=None
        np.savez_compressed(f'out/A_{c}.npz',y=y,**R);json.dump(dict(case=c,repair=k,options=n,cost=C),open(f'out/A_{c}.json','w'));print(c,'n',len(y)-600,k,{a:round(float(acc(p)),1) for a,p in R.items()},C,flush=True)
