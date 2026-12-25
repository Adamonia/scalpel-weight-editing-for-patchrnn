"""Part A: fine-tuning on the 300 labels (recipe in PLAN14), with its cost."""
import sys;from lmref import *
def ste(w): s=w.detach().abs().max()/(2**(LC.BITS-1)-1);return w+(torch.round(w.detach()/s)*s-w.detach())
def fwd_ste(m):
    for x in m.modules():
        if isinstance(x,RLin): x.forward=(lambda x:lambda a:F.linear(a,ste(x.weight),x.bias))(x)
        if isinstance(x,REmb): x.forward=(lambda x:lambda a:F.embedding(a,ste(x.weight)))(x)
def undo(m):
    for x in m.modules(): x.__dict__.pop('forward',None)
for c in sys.argv[1:]:
    kind,lg,sd=c.split('_');m,fw,X,y,sp=case(c);y=np.asarray(y).astype(int);big=lg in lmbig.NM;best=None
    with Cost() as e:
        N=len(m.lm.layers) if big else 12;last=[f'{"lm." if big else ""}layers.{i}.' for i in range(N-4,N)]
        top=lambda n:n.startswith('out.') or any(n.startswith(q) for q in last)
        Q0={n:p.clone() for n,p in m.named_parameters() if top(n) or not big}        # large models: copy only the layers that are trained
        full=[(top if big else (lambda n:True),lr,4) for lr in(1e-5,3e-5,1e-4)] if kind=='l1' else [(top,lr,10) for lr in(3e-5,1e-4,3e-4)]
        for sel,lr,ep in full+[(lambda n:n.startswith('out.'),lr,30) for lr in(1e-3,3e-3,1e-2)]:
            with torch.no_grad(): [p.copy_(Q0[n]) for n,p in m.named_parameters() if n in Q0]
            head=ep==30;[p.requires_grad_(sel(n)) for n,p in m.named_parameters()];P=[p for p in m.parameters() if p.requires_grad];o=torch.optim.AdamW(P,lr,weight_decay=0.);g=np.random.default_rng(int(sd));T_=ep*10;sch=torch.optim.lr_scheduler.LambdaLR(o,lambda k:max(.02,1-k/T_));yy=torch.as_tensor(y)
            if head:
                with torch.no_grad(): Fx=feat(m,fw,X[:300])
            if kind=='l1': fwd_ste(m)          # the rounding is in the loop for the output layer too
            for _ in range(ep):
                p=g.permutation(300)
                for i in range(0,300,32):
                    j=p[i:i+32];l=F.cross_entropy(m.out(Fx[j]) if head else fw(m,X[j]),yy[j]);o.zero_grad();l.backward();o.step();sch.step()
            undo(m);[p.requires_grad_(False) for p in m.parameters()];del o
            with torch.no_grad(): a=float(np.mean(L_(m,fw,X[300:600]).argmax(1)==y[300:600]))
            print('   ',c,'output layer' if head else 'layers',lr,ep,'guard %.1f'%(100*a),flush=True)
            if best is None or a>best[0]: best=(a,('output layer only' if head else 'last 4 layers and output' if (big or kind!='l1') else 'all layers',lr,ep),{n:p.clone() for n,p in m.named_parameters() if sel(n)})
    with torch.no_grad(): [p.copy_(best[2].get(n,Q0[n])) for n,p in m.named_parameters() if n in Q0]
    pr=L_(m,fw,X).argmax(1);np.save(f'out/ftA_{c}.npy',pr);json.dump(dict(recipe=[str(z) for z in best[1]],cost=e.r),open(f'out/ftA_{c}.json','w'));print(c,'fine-tuning %.1f'%(100*np.mean(pr[600:]==y[600:])),best[1],e.r,flush=True)
