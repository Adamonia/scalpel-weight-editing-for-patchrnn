# float reference, sensitivity of each parameter group to rounding, activation statistics for the calibration
import torch,numpy as np
from model import *
m=load();X,y,c,t=diag();y=torch.tensor(np.array(y))
mods={n:x for n,x in m.named_modules() if type(x) in(RLin,REmb)}
def st(sel):
    for n,x in mods.items():
        q=n in sel; x.__class__=(RLin if q else nn.Linear) if hasattr(x,'bias') else (REmb if q else nn.Embedding)
st([]);S={};mk=[None]
m.register_forward_pre_hook(lambda _,a:mk.__setitem__(0,a[0]!=PAD))
def h(n):
    def f(_,a):
        z=a[0]; z=z[mk[0]] if z.dim()==3 else z
        s=S.setdefault(n,[0,0,0]);s[0]+=z.shape[0];s[1]=s[1]+z.double().sum(0);s[2]=s[2]+(z.double()**2).sum(0)
    return f
hs=[x.register_forward_pre_hook(h(n)) for n,x in mods.items() if hasattr(x,'bias')]
R=forward(m,X);[a.remove() for a in hs]
torch.save(dict(S={n:(a[0],(a[1]/a[0]).float(),(a[2]/a[0]-(a[1]/a[0])**2).float()) for n,a in S.items()},R=R),"stats.pt")
def ev(sel,s):
    st(sel);L=forward(m,X);print(f"{s:14s} acc {(L.argmax(1)==y).float().mean():.3f} loss {F.cross_entropy(L,y):.3f} agree {(L.argmax(1)==R.argmax(1)).float().mean():.3f}",flush=True)
ev([],"float")
for g in["word","pos",".q",".k",".v",".o",".up",".down","out"]: ev([n for n in mods if n.endswith(g)],"only "+g)
for i in range(12): ev([f"layers.{i}.down"],f"only {i}.down")
for g in[7,8]: ev([f"layers.{g}.up"],f"only {g}.up")
p=m.pos.weight;print("pos556",p[:,556][:12],p[:,556].std(),"pos210",p[:,210][:6]);print("float wrong true classes",np.unique(y[R.argmax(1)!=y],return_counts=True), "pred",np.unique(R.argmax(1)[R.argmax(1)!=y],return_counts=True))
