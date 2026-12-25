# checks fixed.pt with the same rounding as model.py
from model import *
F=nn.functional;X,y,names,t=diag();y=torch.tensor(np.array(y))
# verify with the unchanged forward of model.py
def lf(s,x): return F.linear(x,q_(s.weight,s.weight.abs().max()/15),s.bias)
RLin.forward=lf;REmb.forward=lambda s,x:q_(F.embedding(x,s.weight),s.weight.abs().max()/15)
m=make();sd=torch.load("fixed.pt",mmap=True);P=dict(m.named_parameters())
for k in P: P[k].data.copy_(sd[k])
m.eval().requires_grad_(False)
O=forward(m,X);torch.save(O,"o_fixed.pt");p=O.argmax(1);f=torch.load("o_float.pt").argmax(1)
print("fixed acc %.3f, agreement with float model %.3f"%((p==y).float().mean(),(p==f).float().mean()))
