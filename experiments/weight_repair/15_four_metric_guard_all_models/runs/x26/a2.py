# cross-layer equalisation (ReLU6-aware) + bias correction by channel means; labels only for reporting
import torch,model,numpy as np,json,sys
from a1 import run,rep
q=model.stored;ident=lambda w,bits=6:w
m=model.load();P=dict(m.named_modules())
names=[n for n,k in P.items() if isinstance(k,(model.Conv,model.Lin))]
W0={n:P[n].weight.data.clone() for n in names};B0={n:P[n].bias.data.clone() for n in names}
def stats(what):
    out={n:[] for n in names};hs=[]
    for n in names:
        def h(mod,i,o,n=n):
            t=o.transpose(0,1).flatten(1) if o.dim()==4 else o.t()
            out[n].append(t.amax(1) if what=='max' else t.double().mean(1))
        hs.append(P[n].register_forward_hook(h))
    l=run(m);[h.remove() for h in hs]
    return l,{n:(torch.stack(v).amax(0) if what=='max' else torch.stack(v).mean(0)) for n,v in out.items()}
model.stored=ident;fl,amax=stats('max');rep('float',fl)
# boundaries: (producers, consumers, relu6?)
bl=[n for n in names if n.startswith('blocks')];G=[]
seq=['conv_stem']+bl+['conv_head','classifier']
def isdw(n):return n.endswith('conv_dw')
for a,b in zip(seq,seq[1:]):
    lin=a.endswith('pwl') or a=='blocks.0.0.conv_pw'
    if not lin and b!='classifier':G.append(([a],[b],True))
st={}
for i,a in enumerate(seq):
    if a.endswith('pwl') or a=='blocks.0.0.conv_pw':
        s=a.split('.')[1];st.setdefault(s,([],[]));st[s][0].append(a);st[s][1].append(seq[i+1])
G+=[(p,c,False) for p,c in st.values()]
G.append((['conv_head'],['classifier'],True))
S={i:torch.ones(len(B0[g[0][0]])) for i,g in enumerate(G)}
def rr(n):r=P[n].weight.data.flatten(1).abs().amax(1);return r/r.max()
def rc(n):
    w=P[n].weight.data;r=w.flatten(1).abs().amax(1) if isdw(n) else w.transpose(0,1).flatten(1).abs().amax(1);return r/r.max()
def scale(n,s,ax):
    w=P[n].weight.data;sh=[1]*w.dim();sh[ax]=-1;w.mul_(s.view(sh))
for it in range(40):
    for i,(p,c,relu) in enumerate(G):
        u=torch.stack([rr(n) for n in p]).amax(0).clamp(min=1e-6);d=torch.stack([rc(n) for n in c]).amax(0).clamp(min=1e-6)
        s=(u/d).sqrt();new=S[i]*s
        if relu:
            a=amax[p[0]]
            lo=(a.clamp(min=1e-3)*1.1/6).clamp(max=1);hi=torch.where(a>=6,torch.ones(()),torch.tensor(1e4))
            new=torch.minimum(torch.maximum(new,lo),hi)
        else: new=new/new.log().mean().exp()
        s=new/S[i];S[i]=new
        for n in p:scale(n,1/s,0);P[n].bias.data.div_(s)
        for n in c:scale(n,s,0 if isdw(n) else 1)
torch.set_printoptions(precision=2)
rep('float CLE',(run(m)),fl);_,mu=stats('mean')
for n in names:
    w=P[n].weight.data;print(n,'sqnr %.1f'%(10*torch.log10(w.pow(2).sum()/(w-q(w)).pow(2).sum())),end='; ')
print();model.stored=q;rep('q6 CLE',run(m),fl)
for n in names:
    acc=[];h=P[n].register_forward_hook(lambda mod,i,o:acc.append((o.transpose(0,1).flatten(1) if o.dim()==4 else o.t()).double().mean(1)))
    run(m);h.remove();P[n].bias.data.add_((mu[n]-torch.stack(acc).mean(0)).float())
rep('q6 CLE+BC',run(m),fl)
E=[]
for i,(p,c,r) in enumerate(G):
    for n in p:E.append(dict(op='vector',name=n+'.weight',axis=0,mode='scale',values=(1/S[i]).tolist()))
    for n in c:E.append(dict(op='vector',name=n+'.weight',axis=0 if isdw(n) else 1,mode='scale',values=S[i].tolist()))
for n in names:E.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=P[n].bias.data.tolist()))
json.dump(E,open('e1.json','w'));torch.save(m.state_dict(),'fixed.pt')
