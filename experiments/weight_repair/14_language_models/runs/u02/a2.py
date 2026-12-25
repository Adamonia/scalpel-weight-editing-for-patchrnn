# cross-layer equalisation (exact scale symmetries, ReLU6 limits measured on data) + bias correction
import torch,json,copy,sys,model as M,numpy as np
from a1 import x,acc,run,Q
TOL=float(sys.argv[1]);OUT=sys.argv[2];IT=60
idf=lambda w,bits=7:w
m=M.load();mods=dict(m.named_modules());names=[n for n,k in mods.items() if hasattr(k,'weight')]
blocks=[n[:-8] for n in names if n.endswith('conv_dw')]
# relu6 inputs: histogram of z per channel in the float model
B=400;W=.1;H={}
def hk(n):
    def f(mod,i,o):
        z=o.transpose(0,1).flatten(1);C=len(z);k=(z/W).clamp(0,B-1).long()+torch.arange(C)[:,None]*B
        H[n]=H.get(n,0)+torch.bincount(k.flatten(),minlength=C*B).view(C,B).double()
    return f
act=[n for n in names if n.endswith('conv_dw') or (n.endswith('conv_pw') and n!='blocks.0.0.conv_pw') or n in('conv_stem','conv_head')]
hs=[mods[n].register_forward_hook(hk(n)) for n in act];M.stored=idf
with torch.no_grad(): [M.forward(m,x[i:i+50]) for i in range(0,150,50)]
[h.remove() for h in hs]
c=(torch.arange(B)+.5)*W;c[0]=0;lim={}
for n in act:
    h=H[n];e6=(h*c.clamp(max=6)**2).sum(1)+1e-9;S=torch.logspace(-1.5,1.5,121)
    ok=torch.stack([(h*(c.clamp(max=6)-c.clamp(max=6/s))**2).sum(1)/e6<=TOL for s in S],1)
    j=torch.arange(121);lo=torch.where(ok,j,999).amin(1);hi=torch.where(ok,j,-1).amax(1);lim[n]=(S[lo.clamp(max=60)],S[hi.clamp(min=60)])
    if n in('conv_stem','blocks.3.2.conv_pw','blocks.3.2.conv_dw','conv_head'): print(n,'scalable down',(lim[n][0]<.5).float().mean().item(),'up x2',(lim[n][1]>2).float().mean().item())
# groups: (producers, consumers, relu-limit)
G=[]
G.append((['conv_stem'],['blocks.0.0.conv_dw'],'conv_stem'))
for b in blocks:
    has=b+'.conv_pwl' in names
    if has: G.append(([b+'.conv_pw'],[b+'.conv_dw'],b+'.conv_pw'))
    G.append(([b+'.conv_dw'],[b+('.conv_pwl' if has else '.conv_pw')],b+'.conv_dw'))
G.append((['conv_head'],['classifier'],'conv_head'))
stages={}
for b in blocks: stages.setdefault(b.split('.')[1],[]).append(b)
ks=sorted(stages)
for i,k in enumerate(ks):
    P=[b+('.conv_pwl' if b+'.conv_pwl' in names else '.conv_pw') for b in stages[k]]
    C=[b+'.conv_pw' for b in stages[k][1:]]+([stages[ks[i+1]][0]+'.conv_pw'] if i+1<len(ks) else ['conv_head'])
    G.append((P,C,None))
wt={n:mods[n].weight.data.clone() for n in names};row={n:torch.ones(wt[n].shape[0]) for n in names};col={n:torch.ones(wt[n].shape[1]) for n in names}
def rng(w,d): return w.abs().transpose(0,d).flatten(1).amax(1)
dw=lambda n:n.endswith('conv_dw')
def cur(n):
    w=wt[n]*row[n].view(-1,*[1]*(wt[n].dim()-1)); return w if dw(n) else w*col[n].view(1,-1,*[1]*(wt[n].dim()-2))
tot=[torch.ones(len(row[P[0]])) for P,C,_ in G]
for it in range(IT):
    for g,(P,C,L) in enumerate(G):
        r=torch.stack([rng(cur(n),0)/cur(n).abs().max() for n in P]).amax(0).clamp(min=1e-6)
        k=torch.stack([rng(cur(n),0 if dw(n) else 1)/cur(n).abs().max() for n in C]).amax(0).clamp(min=1e-6)
        s=(k/r).sqrt(); 
        if L is None: s=s/s.log().mean().exp(); new=(tot[g]*s).clamp(1e-3,1e3)
        else: s=s/s.log().median().exp() if False else s; new=torch.minimum(torch.maximum(tot[g]*s,lim[L][0]),lim[L][1])
        s=new/tot[g];tot[g]=new
        for n in P: row[n]=row[n]*s
        for n in C:
            if dw(n): row[n]=row[n]/s
            else: col[n]=col[n]/s
# biases: follow output scaling only (row for dw includes the input factor)
bs={n:torch.ones(len(row[n])) for n in names}
for g,(P,C,L) in enumerate(G):
    for n in P: bs[n]=tot[g]
ed=[]
for n in names:
    k=mods[n];k.weight.data=cur(n)
    ed.append(dict(op='vector',name=n+'.weight',axis=0,mode='scale',values=row[n].tolist()))
    if not dw(n) and n!='conv_stem': ed.append(dict(op='vector',name=n+'.weight',axis=1,mode='scale',values=col[n].tolist()))
    k.bias.data*=bs[n]
    e0=(Q(wt[n])-wt[n]).norm()/wt[n].norm();r0=rng(wt[n],0);w=k.weight.data;r=rng(w,0)
    if TOL<0: print(f"{n:22s} err {e0:.3f}->{(Q(w)-w).norm()/w.norm():.3f} max/med {r0.max()/r0.median():.1f}->{r.max()/r.median():.1f}")
M.stored=idf;lf=run(m);print('equalised float',acc(lf));M.stored=Q;print('equalised stored',acc(run(m)),flush=True)
# bias correction, sequential, on first 150 images
mu={};idx=slice(0,150)
def rec(n):
    def f(mod,i,o): mu[n]=o.mean((0,2,3)) if o.dim()==4 else o.mean(0)
    return f
def cor(n):
    def f(mod,i,o):
        d=mu[n]-(o.mean((0,2,3)) if o.dim()==4 else o.mean(0));mod.bias.data+=d;return o+(d.view(1,-1,1,1) if o.dim()==4 else d)
    return f
acc_d={}
def cor2(n):
    def f(mod,i,o):
        d=mu[n]-(o.mean((0,2,3)) if o.dim()==4 else o.mean(0));acc_d[n]=acc_d.get(n,0)+d/3;return o+(d.view(1,-1,1,1) if o.dim()==4 else d)
    return f
wq={n:mods[n].weight.data for n in names}
with torch.no_grad():
  for ps in range(2):
    acc_d.clear();b0={n:mods[n].bias.data.clone() for n in names}
    for j in range(0,150,50):
        for n in names: mods[n].bias.data=bF[n].clone() if ps else b0[n].clone()
        M.stored=idf;hs=[mods[n].register_forward_hook(rec(n)) for n in names];M.forward(m,x[j:j+50]);[h.remove() for h in hs]
        for n in names: mods[n].bias.data=b0[n].clone()
        M.stored=Q;hs=[mods[n].register_forward_hook(cor2(n)) for n in names];M.forward(m,x[j:j+50]);[h.remove() for h in hs]
    if ps==0: bF=b0
    for n in names: mods[n].bias.data=b0[n]+acc_d[n]
for n in names: ed.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=mods[n].bias.data.tolist()))
l=run(m);from a1 import y
h=(l.argmax(1)==y).float();print('equalised + bias corr',acc(l),'corr half',h[:150].mean().item(),'other half',h[150:].mean().item())
f=torch.load('logits.pt')[1];print('KL to float ref',(f.softmax(1)*(f.log_softmax(1)-l.log_softmax(1))).sum(1).mean().item())
json.dump(ed,open(OUT,'w'))
