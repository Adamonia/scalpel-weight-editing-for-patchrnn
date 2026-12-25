import torch
from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
R=[(n,a) for n,a in m.named_modules() if type(a) in(RLin,REmb)]
def st(f):
    for n,a in R:
        q=f(n); e=isinstance(a,nn.Embedding); a.__class__=(REmb if e else RLin) if q else (nn.Embedding if e else nn.Linear)
def ev(n,f):
    st(f);l=forward(m,x);print(f"{n:28s} acc {(l.argmax(1)==y).float().mean():.3f} nll {F.cross_entropy(l,y):.3f} kl {F.kl_div(l.log_softmax(1),L0,log_target=True,reduction='batchmean'):.4f}",flush=True)
st(lambda n:False);L0=forward(m,x).log_softmax(1)
for k in["word","pos","out",".q",".k",".v",".o",".up",".down"]:
    ev("only "+k,lambda n:n.endswith(k))
    if k in(".o",".up",".down","pos"):ev("all but "+k,lambda n:not n.endswith(k))
for i in range(12):
  for k in["o","up","down"]:ev(f"only {i}.{k}",lambda n:n==f"layers.{i}.{k}")
