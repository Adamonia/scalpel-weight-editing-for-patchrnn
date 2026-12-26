import torch,numpy as np,model
x,y,c,t=model.diag();y=torch.tensor(y)
m=model.load();b=m.out.bias.clone();W=m.out.weight
L=torch.load("L0.pt")
for a in [0,0.1,0.5,1,-1]:
    l=L-b+a*b; print("bias x",a,(l.argmax(1)==y).float().mean().item(), torch.nn.functional.cross_entropy(l,y).item())
ids=list(range(0,300,6));X=[x[i] for i in ids]
H=[]
hs=[]
def hook(i):
    def f(mod,inp,out):
        o=out[0] if isinstance(out,tuple) else out
        hs.append((i,o.pow(2).mean().sqrt().item(),o.abs().max().item(),torch.nn.functional.cosine_similarity(o.mean(1)[:1],o.mean(1)[1:]).mean().item()))
    return f
for i,l in enumerate(m.lm.layers): l.register_forward_hook(hook(i))
m.lm.norm.register_forward_hook(hook("norm"))
with torch.no_grad(): model.run(m,X)
for h in hs: print(h[0],"rms %.3g max %.3g cos %.3f"%h[1:])
print("Wx",(L-b).std().item(),"b",b.std().item())
