from model import *
import collections
m=load();X,y,c,t=diag();y=torch.tensor(y)
l=forward(m,X);p=l.argmax(1);print(c,"acc",(p==y).float().mean(),"conf",[[int(((y==a)&(p==b)).sum()) for b in(0,1)] for a in(0,1)])
print("lens",np.percentile([len(x) for x in X],[0,25,50,75,100]));d=l[:,1]-l[:,0]
print("diff by class",d[y==0].mean(),d[y==1].mean(),"best thr",max((((d>q).long()==y).float().mean().item(),q.item()) for q in d))
torch.save(l,"base.pt")
for n,q in m.named_parameters():
    q=q.float()
    if q.dim()==1: z=(q-q.median()).abs()/(q-q.median()).abs().median();print(n,"mean %.4f std %.4f max %.3f"%(q.mean(),q.std(),q.abs().max()),"top",z.topk(3).indices.tolist(),[round(v,1) for v in z.topk(3).values.tolist()])
    else:
        r=q.norm(dim=1);k=q.norm(dim=0);f=lambda v:((v-v.median())/(v-v.median()).abs().median())
        a,b=f(r),f(k)
        print(n,"std %.4f max %.3f mean %.5f"%(q.std(),q.abs().max(),q.mean()),"row med %.3f min %.3f max %.3f"%(r.median(),r.min(),r.max()),"rowz",a.abs().topk(min(3,len(a))).indices.tolist(),"col med %.3f min %.3f max %.3f"%(k.median(),k.min(),k.max()),"colz",b.abs().topk(3).indices.tolist(),"zeros",int((q==0).sum()))
for i in range(300):
    if p[i]!=y[i]: print(i,int(y[i]),round(d[i].item(),2),len(X[i]),(t[i][:130] if t else ""))
