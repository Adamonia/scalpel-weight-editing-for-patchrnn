from model import *
import sys
m=load();x,y,c,t=diag();y=torch.tensor(y)
def ev(tag,n=300):
    O=forward(m,x[:n]);print(tag,(O.argmax(1)==y[:n]).float().mean().item(),F.cross_entropy(O,y[:n]).item(),"npred",len(set(O.argmax(1).tolist())),flush=True)
for mod in m.modules():
    if type(mod) is RLin: mod.__class__=nn.Linear
    if type(mod) is REmb: mod.__class__=nn.Embedding
ev("float")
for name,mod in m.named_modules():
    if type(mod) in(nn.Linear,nn.Embedding):
        pass
rounding(m)
def tog(filt,on):
    for name,mod in m.named_modules():
        if filt(name):
            if isinstance(mod,nn.Linear): mod.__class__=RLin if on else nn.Linear
            if isinstance(mod,nn.Embedding): mod.__class__=REmb if on else nn.Embedding
for g,f in [("emb",lambda n:n in("word","pos")),("down",lambda n:n.endswith("down")),("up",lambda n:n.endswith(".up")),("attn",lambda n:n.split('.')[-1] in "qkvo" and "layers" in n),("out",lambda n:n=="out")]:
    tog(f,False);ev("float_"+g,150);tog(f,True)
ev("q150",150)
