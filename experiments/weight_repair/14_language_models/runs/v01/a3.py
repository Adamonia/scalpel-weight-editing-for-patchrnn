import torch,numpy as np,re
import model as M
m=M.load();st=torch.load("float_stats.pt");mx=st["mx"]
P={n:l for n,l in m.named_modules() if isinstance(l,(M.Conv,M.Lin))}
W={n:l.weight.data.clone().double() for n,l in P.items()};B={n:l.bias.data.clone().double() for n,l in P.items()}
F0={n:w.clone() for n,w in W.items()}
dw=lambda n:n.endswith("conv_dw")
def inmax(n,c): return W[n].abs().flatten(1).amax(1) if dw(n) else W[n].abs().transpose(0,1).flatten(1).amax(1)
def outmax(n): return W[n].abs().flatten(1).amax(1)
def sout(n,s): W[n]*=s.view(-1,*[1]*(W[n].dim()-1));B[n]*=s
def sin(n,s):
    if dw(n): W[n]/=s.view(-1,1,1,1)
    else: W[n]/=s.view(1,-1,*[1]*(W[n].dim()-2))
blocks={}
for n in P:
    if n.startswith("blocks"): blocks.setdefault(n.rsplit(".",1)[0],[]).append(n)
seq=[]
bl=list(blocks.values());seq.append(("conv_stem",bl[0][0]))
for b in bl:
    for a,c in zip(b,b[1:]): seq.append((a,c))
# linear residual streams
streams=[];cur=None
for i,b in enumerate(bl):
    k=list(blocks)[i]
    if k.split(".")[2]=="0":
        if cur: cur[1].append(b[0]);streams.append(cur)
        cur=([b[-1]],[])
    else: cur[1].append(b[0]);cur[0].append(b[-1])
cur[1].append("conv_head");streams.append(cur);print(streams)
tot={a:torch.ones(len(B[a])).double() for a,_ in seq}
e=1e-6
for it in range(40):
    for a,c in seq:
        ra=outmax(a)/outmax(a).max()+e;rb=inmax(c,0)/inmax(c,0).max()+e
        s=(rb/ra).sqrt();act=mx[a].double()*tot[a]
        cap=torch.where(mx[a]*1.05<6,6/(1.05*act.clamp(min=1e-3)),torch.ones_like(act))
        sat=mx[a]*1.05>=6
        s=torch.where(sat,torch.ones_like(s),torch.minimum(s,cap)).clamp(1e-3,1e3)
        dead=(outmax(a)<1e-5)|(inmax(c,0)<1e-5);s[dead]=1
        sout(a,s);sin(c,s);tot[a]*=s
    for ws,rs in streams:
        ra=torch.stack([outmax(n)/outmax(n).max() for n in ws]).amax(0)+e;rb=torch.stack([inmax(n,0)/inmax(n,0).max() for n in rs]).amax(0)+e
        s=(rb/ra).sqrt().clamp(1e-2,1e2)
        for n in ws:sout(n,s)
        for n in rs:sin(n,s)
def rel(w):
    q=M.stored(w.float()).double();return (((q-w)**2).flatten(1).sum(1)/(w**2).flatten(1).sum(1).clamp(min=1e-20))
for n in P: print(f"{n:22s} bad ch before {(rel(F0[n])>.02).float().mean():.2f} after {(rel(W[n])>.02).float().mean():.2f} range before {F0[n].max()-F0[n].min():.2f} after {W[n].max()-W[n].min():.2f} fixed(sat) {(mx[n]*1.05>=6).float().mean():.2f}")
torch.save(dict(W={k:v.float() for k,v in W.items()},B={k:v.float() for k,v in B.items()}),"cle.pt")
for n in P:P[n].weight.data=W[n].float();P[n].bias.data=B[n].float()
x,y,_,_=M.diag();y=np.asarray(y);ref=st["logits"].log_softmax(1)
def ev(t):
    with torch.no_grad():o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    print(t,"acc",(o.argmax(1).numpy()==y).mean(),"KL",(ref.exp()*(ref-o.log_softmax(1))).sum(1).mean().item(),flush=True)
q=M.stored;M.stored=lambda w,bits=7:w;ev("CLE float");M.stored=q;ev("CLE stored")
