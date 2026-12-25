exec(open('a4.py').read().split('for l in range(2)')[0])
a='enc.layers.1.'
for s in (0,.25,.4,.5,.6,.75,-.5,-1):
    trial(f"L1lin2 x{s}",lambda P:(P[a+'linear2.weight'].mul_(s)))
    trial(f"L1lin2 w,b x{s}",lambda P:(P[a+'linear2.weight'].mul_(s),P[a+'linear2.bias'].mul_(s)))
sd=m.state_dict()
for n in ['linear1.weight','linear2.weight']:
    U,S,Vt=torch.linalg.svd(sd[a+n],full_matrices=False);res=[]
    for k in range(12):
        def f(P,k=k): P[a+n].sub_(S[k]*torch.outer(U[:,k],Vt[k]))
        mm=copy.deepcopy(m)
        with torch.no_grad(): f(dict(mm.named_parameters()))
        res.append((k,round(S[k].item(),2),ev(mm)))
    print(n,res)
for l in (0,1):
    for n in ['linear1.weight','linear2.weight']:
        v=sd[f'enc.layers.{l}.{n}'];print(l,n,"kurt",round(((v-v.mean())**4).mean().item()/v.var().item()**2,2),"quant",[round(q,3) for q in v.abs().flatten().quantile(torch.tensor([.5,.9,.99,.999])).tolist()])
