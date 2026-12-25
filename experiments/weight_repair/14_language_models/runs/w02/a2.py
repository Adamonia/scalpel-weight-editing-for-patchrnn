import torch,numpy as np,model as M,collections
from scipy.stats import kurtosis
m=M.load();X,y,c,t=M.diag();y=np.array(y);sd=m.state_dict()
L=np.load('logits0.npy');p=L.argmax(1);ok=p==y
print('per layer matrix: uniq frac, kurt, sv max, sv[5],sv med, sv min, stable zero cnt')
for l in range(12):
    for n in ['q','k','v','o','up','down']:
        w=sd[f'layers.{l}.{n}.weight'];S=torch.linalg.svdvals(w);u=w.unique().numel()/w.numel()
        print(l,n,f'{u:.3f} k{kurtosis(w[::4].flatten().numpy()):.2f} {S[0]:.2f} {S[5]:.2f} {S[384]:.3f} {S[700]:.3f} {S[-1]:.4f} z{int((w==0).sum())} m{w.mean():.5f}',end=' | ')
    print()
print('head norms (q,k,v,o) per head')
for l in range(12):
    print(l,*[' '.join(f'{x:.2f}' for x in (sd[f"layers.{l}.{n}.weight"].view(12,64,768).norm(dim=(1,2)) if n!='o' else sd[f"layers.{l}.o.weight"].view(768,12,64).norm(dim=(0,2))).tolist()) for n in 'qkvo'],sep=' / ')
print('dup rows')
for n,w in sd.items():
    if w.dim()==2:
        for d,ww in((0,w),(1,w.T)):
            if ww.shape[0]>4000: r=ww.round(decimals=5); q=torch.unique(r,dim=0).shape[0]; 
            else:
                z=ww/ww.norm(dim=1,keepdim=True).clamp_min(1e-9);C=z@z.T;C.fill_diagonal_(0);mx=C.abs().max();
                if mx>.75: i=C.abs().argmax().item();print(n,d,float(mx),divmod(i,C.shape[0]),int((C.abs()>.75).sum())//2)
                continue
            if q<ww.shape[0]: print(n,d,'dups',ww.shape[0]-q)
print('len vs ok');
ln=np.array([len(x) for x in X])
for a,b in((0,5),(5,7),(7,9),(9,12),(12,16),(16,24),(24,99)): s=(ln>=a)&(ln<b);print(a,b,s.sum(),ok[s].mean() if s.any() else 0)
T=collections.defaultdict(list)
for i,x in enumerate(X):
    for k in set(x): T[k].append(ok[i])
print('token acc',[(k,len(v),round(float(np.mean(v)),2),round(sd['word.weight'][k].norm().item(),2)) for k,v in sorted(T.items(),key=lambda z:np.mean(z[1])) if len(v)>=5][:40])
print([(a,b) for a,b in zip(t[:4],X[:4])])
# activations
h=[];hk=[]
st={}
def mk(n):
    def f(mod,i,o): st.setdefault(n,[]).append((o.abs().mean().item(),o.std().item(),o.abs().max().item(),i[0].std().item()))
    return f
for n,mod in m.named_modules():
    if isinstance(mod,(torch.nn.Linear,torch.nn.LayerNorm)): mod.register_forward_hook(mk(n))
M.forward(m,X)
for l in range(12): print(l,' '.join(f"{n}:{np.mean([a[1] for a in st[f'layers.{l}.{n}']]):.2f}/{np.max([a[2] for a in st[f'layers.{l}.{n}']]):.1f}" for n in ['q','k','v','o','norm1','up','down','norm2']))
for l in range(12):
    print(l,'up big rows',sd[f'layers.{l}.up.weight'].norm(dim=1).topk(4),'down big cols',sd[f'layers.{l}.down.weight'].norm(dim=0).topk(4).indices.tolist())
