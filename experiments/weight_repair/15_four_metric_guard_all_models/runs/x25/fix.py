# Closed-form row repair: W[a]=W[q]+k*u, direction u from synthetic cue pairs + synthetic nuisance covariance.
import torch,numpy as np,json,random
from model import *
random.seed(0);m=load();x,y,c,t=diag();y=np.array(y);W=m.out.weight.data.clone();b=m.out.bias.data.clone()
def feats(us):
    out=[];h=m.out.register_forward_hook(lambda s,i,o:out.append(i[0]))
    with torch.no_grad():
        for i in range(0,len(us),200): forward(m,us[i:i+200])
    h.remove();return torch.cat(out)
idx={}
for s,u in zip(t,x):
    ws=s.split()
    if len(ws)==len(u): idx.update(zip(ws,u))
U=lambda s:[idx[w] for w in s.split() if w in idx]
bad=set("larger wider smaller small largee taller large wide size with using from to google bing yandex deepl deep microsoft duckduckgo polish english french italian german spanish".split())
fill=[w for w in idx if w not in bad and w.isalpha()]
R=random.choice;q=lambda:" ".join(R(fill) for _ in range(R((1,2,2,3,4))))
pre=["find","show me","give me","search for","display","i want"];E1=["google","bing","duckduckgo","gugle"];E2=["google","microsoft","yandex","deepl","bing"]
LG="polish english french italian german spanish".split()
S={k:[] for k in(160,161,137,138,136)}
for _ in range(500):
    w=R(pre)+" "+R([q()+" images",f"images matching {q()}"])+" "+R(["using","with","on"])+" "+R(E1)+" ";n=R(["800 x 600","800 on 600","eight hundred on six hundred","800","eight hundred"])
    S[160].append(U(w+R(["of size ","with size "])+n));S[161].append(U(w+R(["larger","smaller","wider","taller"])+" "+n))
    f=random.sample(LG,2);h=R(["translate ","make translation of ","give me translation of ","do translation of ","show me translation of "])+q()
    z=R([f" to {f[0]} from {f[1]}",f" from {f[1]} to {f[0]}"]);S[137].append(U(h+z));S[138].append(U(h+z+" with "+R(E2)));S[136].append(U(h+f" from {f[1]}"))
F={k:feats(v) for k,v in S.items()};H=feats(x);L0=H@W.T+b;p0=L0.argmax(1).numpy()
def met(p):
    ks=np.unique(y);r=np.mean([(p[y==k]==k).mean() for k in ks]);return round((p==y).mean(),4),round(r,4)
print("synthetic preds",{k:np.bincount((F[k]@W.T+b).argmax(1),minlength=193).argsort()[::-1][:2].tolist() for k in F})
def build(gap,lam,g):          # g: extra share of the parent row, so that the rebuilt class is active only where the parent is
    W1=W.clone();b1=b.clone()
    for a,o in((161,160),(138,137),(136,137)):
        d=F[a].mean(0)-F[o].mean(0);Z=torch.cat([F[k]-F[k].mean(0) for k in(a,o)]);C=Z.T@Z/len(Z)
        u=torch.linalg.solve(C+lam*C.trace()/256*torch.eye(256),d);gp=gap[a];u=u*(gp/(d@u))
        v=g*W[o]+u;v=v+u*((gp-d@v)/gp)                                # keep the class gap at gp
        W1[a]=W[o]+v;b1[a]=b[o]-((F[a].mean(0)+F[o].mean(0))/2)@v
    return W1,b1
def show(W1,b1,v=False):
    p1=(H@W1.T+b1).argmax(1).numpy();r=[round((p1[y==k]==k).mean(),2) for k in(161,160,138,137,136)]
    lost=[(c[y[i]][-30:],c[p1[i]][-30:],t[i]) for i in np.where((p0==y)&(p1!=y))[0]]
    return met(p1),r,"lost",len(lost),lost if v else ""
print(met(p0))
for g161 in(2,4,8):
  for lam in(1,.3,.1):
    for g in(0,.5,1,1.5): print(g161,lam,g,show(*build({161:g161,138:6,136:6},lam,g)))
G={161:4,138:6,136:6};W1,b1=build(G,.3,1);print(show(W1,b1,True),W1[[161,138,136]].norm(dim=1))
ed=[]
for a in(161,138,136):
    ed.append(dict(op="tensor",name="out.weight",mode="set",value=W1[a].tolist(),index=[a,None]));ed.append(dict(op="tensor",name="out.bias",mode="set",value=b1[a].item(),index=[a]))
json.dump(ed,open("fix.json","w"))
