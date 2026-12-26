import model as M,torch,numpy as np
F=torch.nn.functional
m=M.load();X,y,names,txt=M.diag();y=torch.tensor(y)
Xs=X[::3];ys=y[::3]
base=M.q_
def ev(tag):
    O=M.forward(m,Xs);print(tag,(O.argmax(1)==ys).float().mean().item(),F.cross_entropy(O,ys).item(),flush=True)
for b in [6,7,8]:
    M.BITS=b;ev(f"bits{b}")
M.BITS=5
def per(dim):
    def f(x,w):
        s=w.abs().amax(dim,keepdim=True)/15;return torch.round(w/s)*s
    return f
for x in m.modules():
    if type(x) is M.RLin: x.forward=(lambda x:lambda inp:F.linear(inp,per(1)(None,x.weight),x.bias))(x)
ev("perrow")
for x in m.modules():
    if type(x) is M.RLin: x.forward=(lambda x:lambda inp:F.linear(inp,per(0)(None,x.weight),x.bias))(x)
ev("percol")
