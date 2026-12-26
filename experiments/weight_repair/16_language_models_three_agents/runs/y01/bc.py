exec(open("one.py").read().split('only([]);print')[0])
XA,_,_,_=M.diag();cal=sorted(XA[1::3],key=len);L=max(map(len,cal))
T=torch.tensor([list(a)+[1]*(L-len(a)) for a in cal]);mask=(T!=1)
O={n:(mods[n].weight.data.clone(),mods[n].bias.data.clone() if getattr(mods[n],"bias",None) is not None else None) for n in mods}
def setup(Tc):
    for n in mods:
        k=n.split(".")[-1];mods[n].weight.data=O[n][0].clamp(-Tc[k],Tc[k]) if k in Tc else O[n][0].clone()
        if O[n][1] is not None: mods[n].bias.data=O[n][1].clone()
    only(list(mods))
def correct(mode,kinds):
    hs=[]
    for n,x in mods.items():
        k=n.split(".")[-1]
        if k in kinds:
            def h(mod,i,n=n):
                w=mod.weight;s=w.abs().max()/15;ref=O[n][0] if mode=="orig" else w
                mu=i[0][mask].mean(0);mod.bias.data+= (ref-torch.round(w/s)*s)@mu
            hs.append(x.register_forward_pre_hook(h))
    m(T);[h.remove() for h in hs]
for Tc in [{"down":.35,"up":.25},{"down":1,"up":.4},{}]:
    for mode in ["round","orig"]:
        for kinds in [("up","down"),("up","down","q","k","v","o")]:
            setup(Tc);correct(mode,kinds);print(Tc,mode,len(kinds),acc(),flush=True)
