from model import *
import copy
m=load();x,y,names,t=diag();X=torch.from_numpy(x);Y=torch.from_numpy(y)
def ev(mm,g):
    with torch.no_grad(): l=mm(X*g)
    return round((l.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(l,Y).item(),3)
for g in (5,15):
    with torch.no_grad():
        h=m.f[:10](X.unsqueeze(1)*g);l=m.f[10];q=h.var((0,2))/l.running_var;z=(h.mean((0,2))-l.running_mean)/l.running_var.sqrt()
    o=q.argsort()
    print("g",g,"q low",[(int(c),round(q[c].item(),2),round(z[c].item(),2)) for c in o[:6]]);print(" q high",[(int(c),round(q[c].item(),2),round(z[c].item(),2)) for c in o[-10:]])
    w=m.f[9].weight;n=w.flatten(1).norm(dim=1);print(" corr q vs wnorm",np.corrcoef(n.detach(),q)[0,1])
    for S in [(1,),(4,),(7,),(10,),(1,4,7,10)]:
        mm=copy.deepcopy(m)
        for i in S: mm.f[i].train(); mm.f[i].momentum=None; mm.f[i].reset_running_stats()
        print(" bs",S,ev(mm,g))
w=m.f[9].weight.detach()
s=w.std();idx=(w.abs()>3.8*s).nonzero()
print(len(idx),[(i.tolist(),round(w[tuple(i)].item(),3)) for i in idx[:30]])
for n in [0,3,6,9]:
    w=m.f[n].weight.detach(); a=w.abs().flatten(1); 
    print(n,"per-in-channel norm",np.sort(w.transpose(0,1).flatten(1).norm(dim=1).numpy())[[0,1,2,-3,-2,-1]].round(3))
