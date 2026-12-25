import model as M, torch, numpy as np
torch.set_grad_enabled(False)
m=M.load();x,y,c,t=M.diag();y=torch.tensor(np.asarray(y))
q=M.stored
def ev():
    o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)]); return (o.argmax(1)==y).float().mean().item()
layers=[(n,l) for n,l in m.named_modules() if isinstance(l,(M.Conv,M.Lin))]
# only one layer quantized
on=set()
M.stored=lambda w,bits=6: q(w) if id(w) in on else w
for n,l in layers:
    on.clear();on.add(id(l.weight));a=ev()
    if a<0.82: print("only",n,a)
# per channel stats of the early layers
for n,l in layers[:7]:
    w=l.weight.flatten(1)
    print(n,"rowmax",np.round(w.abs().amax(1).numpy(),3)[:40].tolist())
    if w.shape[1]>1 and l.weight.shape[2]==1: print(n,"colmax",np.round(w.abs().amax(0).numpy(),3)[:40].tolist())
    print(n,"bias",np.round(l.bias.numpy(),2)[:40].tolist())
