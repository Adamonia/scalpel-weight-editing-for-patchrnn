import warnings;warnings.filterwarnings("ignore")
from base import *
m=load();N={};X=X[::6]
def hk(n):
    def f(s,a,o):
        w=s.weight;x=a[0].reshape(-1,a[0].shape[-1]);x=x[x.norm(dim=1)<x.norm(dim=1).median()*5]  # without massive tokens
        if n not in E: E[n]=1;st=w.abs().max()/63;e=M.q_(w,w.abs().max()/63)-w;y=x@w.T;r=((x@e.T).norm()/y.norm()).item();R[n]=(r,(w.abs().max()/w.std()).item())
        return F.linear(a[0],w,s.bias)
    return f
F=torch.nn.functional;E={};R={}
for n,x in m.named_modules():
    if type(x) is M.RLin:x.register_forward_hook(hk(n))
    if type(x) is M.REmb:x.__class__=torch.nn.Embedding
M.forward(m,X,50)
for n,(r,z) in sorted(R.items(),key=lambda a:-a[1][0])[:22]: print("%-40s noise/signal %.3f max/std %.0f"%(n,r,z))
print("median",np.median([r for r,_ in R.values()]))
