import torch,numpy as np,collections,warnings;warnings.filterwarnings("ignore")
from model import *
from sklearn.metrics import balanced_accuracy_score as B,f1_score as f,matthews_corrcoef as M
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
h=torch.load("feat.pt");X,y,cn,t=diag();y=np.array(y);cnt=collections.Counter(y);O=h@W.T+b
m4=lambda p:[round(float(v),4) for v in((p==y).mean(),B(y,p),f(y,p,average='macro'),M(y,p))]
# encoder: per-head norms, robust z across heads in layer
for n in "qkvo":
    for l in range(12):
        w=sd[f"layers.{l}.{n}.weight"].float();a=(w.view(12,64,768).pow(2).sum((1,2)) if n!="o" else w.view(768,12,64).pow(2).sum((0,2))).sqrt()
        if l in range(12): print(n,l,"heads",np.round(a.numpy(),1).tolist())
# LOO centroid separability (diagnostic only)
cl=[c for c in cnt if cnt[c]>=2];D=[];hh=torch.nn.functional.normalize(h-h.mean(0),dim=1)
ok=collections.Counter()
for i in range(300):
    if cnt[y[i]]<2: continue
    sc={c:float(hh[i]@torch.nn.functional.normalize(hh[[j for j in range(300) if y[j]==c and j!=i]].mean(0),dim=0)) for c in cl};ok[y[i]]+=max(sc,key=sc.get)==y[i]
print("LOO centroid",sum(ok.values())/sum(cnt[c] for c in cl),"head on same",np.mean([O[i].argmax()==y[i] for i in range(300) if cnt[y[i]]>=2]),{cn[c][-30:]:(ok[c],cnt[c]) for c in cl if cnt[c]>4})
_,_,V=torch.linalg.svd(W-W.mean(0),full_matrices=False);s=(W-W.mean(0))@V[0];s=s*torch.sign(s[137])
nm=W.norm(dim=1);z=lambda a:(a-a.mean())/a.std()
C=torch.nn.functional.normalize(W-W.mean(0),dim=1);C=C@C.T;C.fill_diagonal_(-1);nn2=C.topk(5)[0].mean(1)
own=torch.tensor([O[i,y[i]] for i in range(300)]);gap=own-torch.tensor([O[i][[k for k in range(193) if k!=y[i]]].max() for i in range(300)])
for nme,pv in dict(s=s,b=-b,norm=nm,nn=nn2,mix=z(s)+z(-b)+z(nm)+z(nn2)).items():
    cs=list(cnt);print("proxy",nme,"class-corr with margin",round(np.corrcoef([pv[c].item() for c in cs],[gap[y==c].mean().item() for c in cs])[0,1],3))
    for a in (.25,.5,.75,1,1.25,1.5,2,2.5): print("   bias add",a,m4((O+a*z(pv)).argmax(1).numpy()),"| scale row",m4((h@(W*(1+.12*a*z(pv))[:,None]).T+b).argmax(1).numpy()))
