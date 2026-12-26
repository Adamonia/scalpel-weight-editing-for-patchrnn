import torch,model as M,numpy as np
m=M.load();x,y,c,_=M.diag();y=torch.tensor(np.array(y));o,f,acc=torch.load("act.pt");W=m.classifier.weight.data;b=m.classifier.bias.data
p=o.argmax(1);pc=torch.bincount(p,minlength=100).float();ml=o.mean(0);oh=torch.nn.functional.one_hot(y,100).bool()
pos=o[oh].view(-1)[torch.argsort(y,stable=True).argsort()] if 0 else torch.stack([o[y==k,k].mean() for k in range(100)]);neg=torch.stack([o[y!=k,k].mean() for k in range(100)]);nsd=torch.stack([o[y!=k,k].std() for k in range(100)])
P=torch.stack([f[y==k].mean(0) for k in range(100)]);P0=P-f.mean(0);W0=W-W.mean(0)
A=torch.nn.functional.normalize(W0,dim=1)@torch.nn.functional.normalize(P0,dim=1).T
al=A.diag();print("align min",[(int(i),round(float(al[i]),2),int(A[i].argmax())) for i in al.argsort()[:10]],"median",al.median());print("row not matching own proto",[(k,int(A[k].argmax())) for k in range(100) if A[k].argmax()!=k])
V=dict(norm=W.norm(dim=1),bias=b,mean_logit=ml,wmu=W@f.mean(0),pred=pc,pos=pos,neg=neg,nsd=nsd,align=al,idx=torch.arange(100.),featnorm=P.norm(dim=1));print(list(V));print(np.round(np.corrcoef(torch.stack(list(V.values())).numpy()),2))
acc=lambda q:round(float((q.argmax(1)==y).float().mean()),4)
print("base",acc(o),"nobias",acc(o-b),"center",acc(o-ml),"norm rows",acc((o-b)/W.norm(dim=1)+b),"loss",torch.nn.functional.cross_entropy(o,y))
for t in (.5,1,1.5): print(t,acc(o-t*ml))
print("per class: id norm bias ml pos neg nsd pred rec")
for k in ml.argsort(descending=True).tolist(): print(k,c[k],*[round(float(V[s][k]),2) for s in("norm","bias","mean_logit","pos","neg","nsd","pred")],int(((p==y)&(y==k)).sum()))
print("feat mean",f.mean(0).min(),f.mean(0).median(),f.mean(0).max(),"col norm W",W.norm(dim=0).min(),W.norm(dim=0).median(),W.norm(dim=0).max())
cn=W.norm(dim=0);print("col outl",cn.argsort(descending=True)[:8].tolist(),cn.sort(descending=True)[0][:8],cn.sort()[0][:5])
# quant levels, kernel stats per layer
from scipy.stats import kurtosis
for n,q in m.named_modules():
    if isinstance(q,(M.Conv,M.Lin)):
        w=q.weight.data;r=w.flatten(1);u=torch.unique(w);rn=r.norm(dim=1);g=torch.nn.functional.normalize(r-(r.mean(1,keepdim=True) if r.shape[1]>9 else 0),dim=1);C=(g@g.T).fill_diagonal_(0)
        sv=torch.linalg.svdvals(r) if min(r.shape)>9 else torch.ones(2)
        print("%-22s levels %d kurt %.1f zerofrac %.2f rownorm %.2f/%.2f/%.2f dupcos %.3f sv %.2f %.2f %.2f %.3f"%(n,len(u),kurtosis(r.flatten().numpy()),(w==0).float().mean(),rn.min(),rn.median(),rn.max(),C.max(),sv[0],sv[1],sv.median(),sv[-1]))
