import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M, copy
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
X=torch.from_numpy(np.asarray(x))*5
def ev(mod):
    with torch.no_grad(): p=mod(X).argmax(1).numpy()
    return (p==y).mean().round(3), np.bincount(p,minlength=10).tolist()
print('base',ev(m))
W=m.f[9].weight.detach().clone(); sh=W.shape
U,s,Vt=torch.linalg.svd(W.reshape(sh[0],-1),full_matrices=False)
for name,ss in [('clip s1 to s2',torch.cat([s[1:2],s[1:]])),('drop s1',torch.cat([torch.zeros(1),s[1:]]))]:
    r=copy.deepcopy(m)
    Wn=(U*ss)@Vt
    with torch.no_grad(): r.f[9].weight.copy_(Wn.reshape(sh))
    print(name, ev(r))
# rank-1 contribution share in layer-9 pre-BN activations
with torch.no_grad():
    z=X.unsqueeze(1)
    for j,l in enumerate(m.f[:9]): z=l(z)
    cols=torch.nn.functional.unfold
    zc=torch.nn.functional.conv1d(z,m.f[9].weight,m.f[9].bias,stride=2,padding=2)
    full=zc
    z1=torch.nn.functional.conv1d(z,(s[0]*U[:,0:1]@Vt[0:1]).reshape(sh),None,stride=2,padding=2)
    print('share of var from rank1 term', float(z1.var()/(full.var())))
