exec(open("f.py").read().split("for a,b,relu in P:")[0])
import copy
def stat(m):
    o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)]); return torch.nn.functional.cross_entropy(o,y).item(),(o.argmax(1)==y).float().mean().item()
m=M.load();base=stat(m);log=[]
for step in range(10):
    best=None
    for a,b,r in P:
        w=dict(m.named_modules())[a].weight.abs().flatten(1).amax(1)
        for f in [.75,.5,.35,.2,.1]:
            T=float(w.max())*f; n=copy.deepcopy(m);cap(n,a,b,T);s=stat(n)
            if best is None or s[0]<best[0][0]: 
                if ev(n,0)>=0.83: best=(s,a,b,T,n)
    if best[0][0]>base[0]-0.03: break
    base,a,b,T,m=best;log.append((a,b,T));print(a,round(T,3),"q loss %.3f acc %.3f"%base,"float",ev(m,0),flush=True)
torch.save((log,m.state_dict()),"greedy.pt")
