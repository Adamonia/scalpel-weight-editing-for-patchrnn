import model as M,torch,numpy as np
F=torch.nn.functional
m=M.load();X,y,names,txt=M.diag();y=torch.tensor(y)
sub=list(range(0,300,3));Xs=[X[i] for i in sub];ys=y[sub]
res={}
def hook(n):
    def h(mod,inp,out):
        x=inp[0];w=mod.weight;s=w.abs().max()/15
        f=F.linear(x,w,mod.bias);e=out-f
        r=(e.norm()/(f-f.reshape(-1,f.shape[-1]).mean(0)).norm()).item();res.setdefault(n,[]).append(r)
    return h
hs=[x.register_forward_hook(hook(n)) for n,x in m.named_modules() if type(x) is M.RLin]
M.forward(m,Xs)
for h in hs:h.remove()
for n,v in res.items():
    w=m.get_submodule(n).weight;s=w.abs().max()/15
    print(f"{n:18s} relerr {np.mean(v):.3f} frac0 {(w.abs()<s/2).float().mean():.3f} werr {((M.q_(w,s)-w).norm()/w.norm()).item():.3f}")
def ev():
    O=M.forward(m,Xs);return (O.argmax(1)==ys).float().mean().item(),F.cross_entropy(O,ys).item()
def setq(mods,on):
    for x in mods:
        if isinstance(x,torch.nn.Linear): x.__class__=M.RLin if on else torch.nn.Linear
        if isinstance(x,torch.nn.Embedding): x.__class__=M.REmb if on else torch.nn.Embedding
print("base",ev())
for name,mods in [("emb",[m.word,m.pos]),("out",[m.out])]+[(f"L{i}",list(l.modules())) for i,l in enumerate(m.layers)]:
    setq(mods,False);print(name,"float",ev(),flush=True);setq(mods,True)
