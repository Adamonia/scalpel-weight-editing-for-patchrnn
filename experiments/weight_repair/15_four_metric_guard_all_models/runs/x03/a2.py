import torch,numpy as np,model as M
m=M.load();x,y,c,t=M.diag();x=x[::3].copy();y=torch.as_tensor(np.asarray(y))[::3]
S=M.stored;on=set();P={id(p):n for n,p in m.named_parameters()}
M.stored=lambda w,bits=6:S(w) if P[id(w)] in on else w
def run():
    with torch.no_grad(): l=torch.cat([M.forward(m,x[i:i+10]) for i in range(0,100,10)])
    return (l.argmax(1)==y).float().mean().item(),torch.nn.functional.cross_entropy(l,y).item()
W=[n for n,p in m.named_parameters() if p.dim()>1]
print('float',run())
for n in W:
    on={n};r=run();w=dict(m.named_parameters())[n].data
    a=w.flatten(1).abs().amax(1).sort(descending=True);b=w.transpose(0,1).flatten(1).abs().amax(1).sort(descending=True)
    print(f"{n:32s} only-quant acc {r[0]:.2f} loss {r[1]:.3f} out",[f"{v:.2g}@{i}" for v,i in zip(a[0][:5].tolist(),a[1].tolist())],'in',[f"{v:.2g}@{i}" for v,i in zip(b[0][:4].tolist(),b[1].tolist())],flush=True)
