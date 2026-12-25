import torch,sys
import model as M
from model import *
m=load();X,y,names,t=diag();y=torch.tensor(np.array(y))
F=nn.functional
def lin(s,x): return F.linear(x,s.weight if s.fl else q_(s.weight,s.weight.abs().max()/15),s.bias)
def emb(s,x): w=F.embedding(x,s.weight);return w if s.fl else q_(w,s.weight.abs().max()/15)
RLin.forward=lin;REmb.forward=emb
mods={n:x for n,x in m.named_modules() if isinstance(x,(RLin,REmb))}
def go(tag,f):
    for n,x in mods.items(): x.fl=f(n)
    O=forward(m,X);print(tag,"acc %.3f"%(O.argmax(1)==y).float().mean(),flush=True);return O
torch.save(go("all float",lambda n:True),"o_float.pt")
go("only embed quantized",lambda n:"embed" not in n)
go("only out quantized",lambda n:n!="out")
go("only attn quantized",lambda n:"self_attn" not in n)
go("only mlp quantized",lambda n:"mlp" not in n)
