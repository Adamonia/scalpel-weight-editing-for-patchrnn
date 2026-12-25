exec(open('f.py').read().split('orig={')[0])
names=[n for n in P if isinstance(P[n],(Conv,Lin))]
def layer_means(n,N,quant):
    model.stored=q if quant else (lambda w,bits=6:w)
    acc=[]
    h=P[n].register_forward_hook(lambda mod,i,o: acc.append(o.mean((0,2,3)) if o.dim()==4 else o.mean(0)))
    with torch.no_grad():
        for i in range(0,N,50): forward(m,x[i:i+50])
    h.remove();model.stored=q; return sum(acc)/len(acc)
def bias_correct(N=100):
    # targets from float net
    tg={}
    hs=[P[n].register_forward_hook(lambda mod,i,o,n=n: tg.setdefault(n,[]).append(o.mean((0,2,3)) if o.dim()==4 else o.mean(0))) for n in names]
    ev(N,False);[h.remove() for h in hs]
    class Stop(Exception): pass
    # cached-prefix not needed: one pass, correcting each layer as data flows
    def fix(mod,i,o,n):
        d=sum(tg[n])/len(tg[n])-(o.mean((0,2,3)) if o.dim()==4 else o.mean(0))
        mod.bias.data+=d; return o+(d.view(1,-1,1,1) if o.dim()==4 else d)
    hs=[P[n].register_forward_hook(lambda mod,i,o,n=n: fix(mod,i,o,n)) for n in names]
    with torch.no_grad(): forward(m,x[:N])
    [h.remove() for h in hs]
orig={k:v.clone() for k,v in m.state_dict().items()}
for eq in [False,True]:
    m.load_state_dict(orig)
    if eq: equalize(10,6,8)
    bias_correct(100); print(eq,"q",ev(),flush=True)
    torch.save(m.state_dict(),f"cand_{int(eq)}.pt")
