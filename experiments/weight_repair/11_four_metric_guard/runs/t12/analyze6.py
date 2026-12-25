import sys; sys.path.insert(0,'/home/claude/runs11/t12')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag()
X0=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
def bacc(lo):
    p=(lo[:,1]>lo[:,0]).astype(int)
    return 0.5*((p[y==1]==1).mean()+(p[y==0]==0).mean())
with torch.no_grad():
    base=bacc(m(X0).numpy()); print("base bacc",round(base,3))
    res=[]
    for j in range(63):
        X=X0.clone(); X[:,j]=0; res.append(bacc(m(X).numpy())-base)
    res=np.array(res); print("input col ablation delta bacc: most negative (harm when removed means helpful):")
    print(np.argsort(res)[:8].tolist(), np.sort(res)[:8].round(3).tolist())
    print("most positive (removing helps):", np.argsort(-res)[:8].tolist(), np.sort(-res)[:8].round(3).tolist())
    # hidden unit ablation in l3 and l2 (zero the unit's output, via outgoing weight)
    h1=torch.relu(m.l1(X0)); h2=torch.relu(m.l2(h1))
    for name,layer in [("l2",m.l2),("l3",m.l3)]:
        pass
    h3=torch.relu(m.l3(h2))
    Wo=m.out.weight
    d=[]
    for k in range(128):
        lo=m.out(h3 - torch.zeros_like(h3).index_fill_(1,torch.tensor([k]),0) * 0)  # placeholder base
        h=h3.clone(); h[:,k]=0; d.append(bacc(m.out(h).numpy())-base)
    d=np.array(d); print("h3 unit ablation top helpful-to-remove", np.argsort(-d)[:6].tolist(), np.sort(-d)[:6].round(3).tolist())
    print("h3 unit ablation most harmful", np.argsort(d)[:6].tolist(), np.sort(d)[:6].round(3).tolist())
