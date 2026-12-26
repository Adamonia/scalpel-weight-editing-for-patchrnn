import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y);W=m.out.weight.data;b=m.out.bias.data
def feats(us):
    out=[];h=m.out.register_forward_hook(lambda s,i,o:out.append(i[0]))
    with torch.no_grad(): forward(m,us)
    h.remove();return out[0]
H=feats(x)
idx={}
for s,u in zip(t,x):
    ws=s.split()
    if len(ws)==len(u):
        for w,q in zip(ws,u): idx[w]=q
cond=[w for w in idx if any(k in w for k in("larg","small","wide","tall","bigg","narrow","great","short","high","less"))];print("cond",cond)
eng=[w for w in idx if any(k in w for k in("goog","gug","bing","yand","deep","microsoft","duck"))];print("eng",eng)
sizew=("size","sized")
# cue shift for 160: replace "of/with size" by condition word
pa=[];pq=[]
for i in np.where(y==160)[0]:
    ws=t[i].split();u=list(x[i])
    if len(ws)!=len(u) or "size" not in ws: continue
    j=ws.index("size")
    for w in("larger","smaller","wider","taller"):
        if w in idx: pa.append(u[:j-1]+[idx[w]]+u[j+1:]);pq.append(u)
D1=feats(pa)-feats(pq)
pa=[];pq=[]
for i in np.where(y==137)[0]:
    u=list(x[i])
    for w in("google","microsoft","yandex","deepl","bing"):
        if w in idx: pa.append(u+[idx["with"],idx[w]]);pq.append(u)
D2=feats(pa)-feats(pq)
for D,a,q in((D1,161,160),(D2,138,137)):
    d=D.mean(0);e=H[y==a].mean(0)-H[y==q].mean(0);print(a,"n",len(D),"cue shift",d.norm().item(),"consistency",(d.norm()/D.norm(dim=1).mean()).item(),"cos centroid diff",(d@e/d.norm()/e.norm()).item())
    print("  readout by the row difference",(D@(W[a]-W[q])).mean().item(), "centroid", (e@(W[a]-W[q])).item())
    A=H[y==a];B=H[y==q]
    # pooled within-class covariance of both classes, shrunk
    Z=torch.cat([A-A.mean(0),B-B.mean(0)]);S=Z.T@Z/len(Z)
    for nm,v in(("cue",d),("cent",e)):
        for lam in(None,1.,.3,.1):
            u=v if lam is None else torch.linalg.solve(S+lam*S.trace()/256*torch.eye(256)*5,v)
            u=u/u.norm();pA=A@u;pB=B@u;th=(pA.mean()+pB.mean())/2
            print("  ",nm,lam,"auc",round((pA[:,None]>pB[None]).float().mean().item(),3),"tpr",round((pA>th).float().mean().item(),2),"tnr",round((pB<th).float().mean().item(),2))
# how the row family splits: does the trained row point along its own class mean?
g=H.mean(0);cs=[]
for k in np.unique(y):
    v=H[y==k].mean(0)-g;cs.append((torch.cosine_similarity(v,W[k]-W.mean(0),dim=0).item(),k,(y==k).sum()))
cs.sort();print([(round(a,2),k,n,c[k][-34:]) for a,k,n in cs[:22]]);print("median",np.median([a for a,_,_ in cs]))
