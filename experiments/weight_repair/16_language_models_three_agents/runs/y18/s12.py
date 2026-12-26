from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
idx=list(range(0,300,4));X=[x[i] for i in idx];Y=y[idx]
def ev():
    O=forward(m,X);return round((O.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(O,Y).item(),3)
P=dict(m.named_parameters())
def trial(tag,filt,f):
    s={n:p.clone() for n,p in P.items() if filt(n)}
    for n in s:P[n].mul_(f)
    print(tag,f,ev(),flush=True)
    for n in s:P[n].copy_(s[n])
import sys
B=lambda n:n.endswith("bias") and "norm" not in n and n!="out.bias"
if sys.argv[1]=="round":
    for f in [0,0.25,0.75]: trial("allbias",B,f)
    for tag,g in [("normw",lambda n:"norm" in n and n.endswith("weight") and n.startswith("layers")),("normb",lambda n:"norm" in n and n.endswith("bias"))]:
        for f in [0.5,1.5]: trial(tag,g,f)
else:
    for mm in m.modules():
        if type(mm) is RLin: mm.__class__=nn.Linear
        if type(mm) is REmb: mm.__class__=nn.Embedding
    print("float",ev())
    for f in [0,0.5,1.5]: trial("allbias",B,f)
