import model as M, torch, numpy as np
torch.set_grad_enabled(False)
m=M.load();x,y,c,t=M.diag();y=torch.tensor(np.asarray(y))
def ev(n=300):
    o=torch.cat([forward(m,x[i:i+50]) for i in range(0,n,50)]); return (o.argmax(1)==y[:n]).float().mean().item(), torch.nn.functional.cross_entropy(o,y[:n]).item()
forward=M.forward
q=M.stored
M.stored=lambda w,bits=6:w
print("float",ev())
M.stored=q
layers=[(n,l) for n,l in m.named_modules() if isinstance(l,(M.Conv,M.Lin))]
# one layer kept float at a time
for n,l in layers:
    f=l.forward
    if isinstance(l,M.Conv): l.forward=lambda z,l=l:l._conv_forward(z,l.weight,l.bias)
    else: l.forward=lambda z,l=l:torch.nn.functional.linear(z,l.weight,l.bias)
    a=ev()
    del l.forward
    print(n,"%.3f %.3f"%a)
print("base",ev())
