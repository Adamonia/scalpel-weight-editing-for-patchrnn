import torch,numpy as np
from model import *
m=load();x,y,c,_=diag();y=np.array(y)
print(len(x),np.asarray(x).shape,len(set(y)),c[:5])
mods=dict(m.named_modules());S={}
def bnof(n):
    if n=='conv_stem': return mods['bn1']
    if n=='conv_head': return mods['bn2']
    p,l=n.rsplit('.',1)
    d=dict(conv_dw='bn1',conv_pw='bn2') if n.startswith('blocks.0') else dict(conv_pw='bn1',conv_dw='bn2',conv_pwl='bn3')
    return mods[p+'.'+d[l]]
def hk(n):
    def f(mod,i,o): S[n]=(o.mean((0,2,3)),o.var((0,2,3)))
    return f
if __name__=='__main__':
    for n,k in mods.items():
        if isinstance(k,nn.Conv2d): k.register_forward_hook(hk(n))
    with torch.no_grad(): L=forward(m,x)
    p=L.argmax(1).numpy(); bc=np.bincount(p,minlength=100)
    print("acc",(p==y).mean(),"pred counts",np.sort(bc)[::-1][:12],np.argsort(-bc)[:8],"true",np.bincount(y,minlength=100).max())
    for n,k in mods.items():
        if isinstance(k,(nn.Conv2d,nn.Linear)):
            w=k.weight.data;q=stored(w);r=w.flatten(1).abs().max(1)[0];st=(w.max()-w.min())/63
            s=f"{n:20s} {w.min():.3f} {w.max():.3f} k{w.abs().max()/w.std():.1f} qe{((q-w)**2).sum()/(w**2).sum():.4f} cr{r.max()/r.median():.1f}@{r.argmax()} min{r.min()/r.median():.3f} lev{r.median()/st:.1f}"
            if n in S:
                bn=bnof(n);mu,v=S[n];R=(v+1e-9)/(bn.running_var+1e-9);d=(mu-bn.running_mean)/(bn.running_var+1e-5).sqrt()
                s+=f" | vr{R.median():.2f} {R.min():.2f} {R.max():.2f} ms{d.abs().median():.2f} {d.abs().max():.2f}@{d.abs().argmax()} g[{bn.weight.min():.2f},{bn.weight.median():.2f},{bn.weight.max():.2f}] b[{bn.bias.min():.2f},{bn.bias.max():.2f}]"
            print(s)
    b=m.classifier.bias.data;print("bias",b.min(),b.max(),b.std(),b.abs().topk(5))
    wn=m.classifier.weight.data.norm(dim=1);print("norm",wn.min(),wn.median(),wn.max(),wn.topk(4),(-wn).topk(4))
