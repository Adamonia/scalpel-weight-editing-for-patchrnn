import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
base=M.load();x,y,cn,t=M.diag();x=np.asarray(x);y=np.asarray(y)
def ev(m):
    with torch.no_grad(): p=M.forward(m,x).argmax(1).numpy()
    return round((p==y).mean(),3),[round((p[y==c]==c).mean(),2) for c in range(3)]
W=base.own[0].weight.detach().numpy().astype(np.float64)
U,S,Vt=np.linalg.svd(W,full_matrices=False)
print('top S',S[:4].round(2))
for i in range(3):
    v=Vt[i];top=np.argsort(np.abs(v))[::-1][:20]
    print('comp',i,'u',U[:,i].round(2)[:8],'\n  top cols',top[:20],'\n  loadings',v[top[:10]].round(2))
    print('  energy frac top20 cols',round((v[top]**2).sum(),3))
for k in [1,2,3]:
    m=copy.deepcopy(base)
    Wk=(U[:,:k]*S[:k])@Vt[:k]
    with torch.no_grad(): m.own[0].weight.copy_(torch.tensor(W-Wk,dtype=torch.float32))
    print('remove rank',k,ev(m))
    m=copy.deepcopy(base)
    with torch.no_grad(): m.own[0].weight.copy_(torch.tensor(Wk,dtype=torch.float32))
    print('keep rank only',k,ev(m))
