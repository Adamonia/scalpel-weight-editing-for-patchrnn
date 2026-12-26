exec(open("f.py").read().split('for k in')[0])
hs={}
def hook(i):
    def f(mod,inp,out):
        o=out[0] if isinstance(out,tuple) else out
        hs[i]=(o.pow(2).mean().sqrt().item(),o.abs().max().item(),o[:,1:].abs().max().item(),int(o[0,0].abs().argmax()))
    return f
for i,l in enumerate(m.lm.layers): l.register_forward_hook(hook(i))
m.lm.norm.register_forward_hook(hook(99))
for tag,p in [("float",lambda n:False),("round",lambda n:True)]:
    setr(p)
    with torch.no_grad(): model.run(m,X[:10])
    for k,v in hs.items(): print(tag,k,"rms %.3g max %.3g max_rest %.3g ch %d"%v)
