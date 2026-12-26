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
if sys.argv[1]=="float":
    for mm in m.modules():
        if type(mm) is RLin: mm.__class__=nn.Linear
        if type(mm) is REmb: mm.__class__=nn.Embedding
    for f in [0.5,1.5]: trial("allbias",lambda n:n.endswith("bias") and "norm" not in n and n!="out.bias",f)
else:
    for k in ["q","k","v","o","up","down"]:
        for f in [0,0.5]: trial(k,lambda n:n.endswith(f".{k}.bias"),f)
