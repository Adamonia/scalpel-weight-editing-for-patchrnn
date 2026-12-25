from model import *
m=load();x,y,c,t=diag();y=np.asarray(y);yt=torch.from_numpy(y)
P=dict(m.named_parameters())
with torch.no_grad():
    def ev():
        o=forward(m,x);p=o.argmax(1).numpy();return round(float((p==y).mean()),3),[round(float((p[y==k]==k).mean()),2) for k in range(3)]
    for n in ["own.0.weight","nb.0.weight","own.1.weight","nb.1.weight","own.2.weight","nb.2.weight"]:
        p=P[n];o=p.clone();U,s,V=torch.linalg.svd(o,full_matrices=False)
        print(n,"sv",np.round(s[:14].numpy(),2).tolist())
        for r in [2,3,6,12]:
            if r<len(s): p.copy_((U[:,:r]*s[:r])@V[:r]);print("  rank",r,ev())
        for i in range(min(4,len(s))):
            p.copy_(o-2*s[i]*torch.outer(U[:,i],V[i]));a=ev();p.copy_(o-s[i]*torch.outer(U[:,i],V[i]));print("  comp",i,"flip",a,"drop",ev())
        p.copy_(o)
    # frequency vs column norm
    fr=(FEATURES>0).float().mean(0)
    for n in ["own.0.weight","nb.0.weight"]:
        cn=P[n].norm(dim=0);res=cn/(cn.median())
        top=res.argsort(descending=True)[:6];print(n,[(int(j),round(float(cn[j]),2),round(float(fr[j]),3)) for j in top],np.corrcoef(cn,fr)[0,1])
