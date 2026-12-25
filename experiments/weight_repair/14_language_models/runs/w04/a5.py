import torch,numpy as np
from model import *
from collections import Counter,defaultdict
X,y,names,txt=diag();y=np.array(y);sd=torch.load("weights.pt",weights_only=True,mmap=True);T=torch.tensor(y)
W=sd["out.weight"].float();b=sd["out.bias"].float();q=sorted(range(300),key=lambda i:len(X[i]));P=torch.empty(300,768);P[q]=torch.load("pool.pt");O=P@W.T+b;p=O.argmax(1).numpy();ok=p==y
def met(O):
    p=O.argmax(1).numpy();cl=sorted(set(y));rec=np.mean([(p[y==c]==c).mean() for c in cl]);al=sorted(set(y)|set(p));f=np.mean([2*((p==c)&(y==c)).sum()/((p==c).sum()+(y==c).sum()) for c in al])
    t=np.bincount(y,minlength=167).astype(float);u=np.bincount(p,minlength=167).astype(float);c=(p==y).sum();s=300.;mc=(c*s-t@u)/np.sqrt((s*s-u@u)*(s*s-t@t));return "%.3f %.3f %.3f %.3f"%((p==y).mean(),rec,f,mc)
print("base",met(O));m=O.mean(0);s=O.std(0);med=O.median(0).values
for t in(.25,.5,.75,1,1.5,2): print("mean-sub",t,met(O-t*m),"| median",met(O-t*med),"| sd-div",met((O-m)/s**t+0*m),"| sd-div nomean",met(O/s**t),"| rownorm",met(O/W.norm(dim=1)**t))
u=P.mean(0);cu=F.cosine_similarity(W,u[None]);print("cos row,mean feature  corr with m",np.corrcoef(cu,m)[0,1])
C=np.bincount(y,minlength=167);print("corr diag count: ml %.2f norm %.2f bias %.2f sd %.2f"%tuple(np.corrcoef(C,z)[0,1] for z in(m,W.norm(dim=1),b,s)))
rec=np.array([ok[y==c].mean() if C[c] else np.nan for c in range(167)]);has=C>0
for nm,z in(("ml",m),("norm",W.norm(dim=1)),("b",b),("sd",s),("max",O.max(0).values),("p99",O.quantile(.98,0))): print("corr recall",nm,round(np.corrcoef(rec[has],z.numpy()[has])[0,1],2))
print("max logit per class sorted, lowest",[(names[i],round(O[:,i].max().item(),1),C[i]) for i in O.max(0).values.argsort()[:45]])
print("pred zero classes in diag",[(names[c],C[c]) for c in range(167) if C[c] and not (p==c).any()])
# token errors
d=defaultdict(list)
for i,x in enumerate(X):
    for t in set(x): d[t].append(ok[i])
E_=sd["word.weight"].float();n=E_.norm(dim=1);loc=torch.stack([n[max(0,i-200):i+200].median() for i in range(0,31002)]);mu=E_.mean(0);cc=F.cosine_similarity(E_,mu[None]);r=n/loc
print("tokens",sorted([(round(1-np.mean(v),2),len(v),t,round(r[t].item(),2),round(cc[t].item(),2)) for t,v in d.items() if len(v)>=5],reverse=True)[:30])
# norm change since pretraining and neighbours of used tokens
print("norm ratio lowest",[(int(i),round(r[i].item(),2)) for i in r.argsort()[:25]],"highest",[(int(i),round(r[i].item(),2)) for i in r.argsort(descending=True)[:25]])
R=(E_-E_.mean(0))/E_.std(0);g=R.abs().max(1).values;print("z max top",[(int(i),round(g[i].item(),1)) for i in g.argsort(descending=True)[:20]])
Eu=F.normalize(E_-mu,dim=1);S=[];
for t,name in((4383,"diciendo"),(28054,"reproduce"),(4744,"muestra"),(3817,"fa"),(14029,"publica"),(13886,"twitter?"),(4837,"mensaje"),(7207,"imagenes"),(7289,"abre")): v,i=(Eu@Eu[t]).topk(5);print(name,[(int(a),round(c.item(),2)) for a,c in zip(i,v)])
