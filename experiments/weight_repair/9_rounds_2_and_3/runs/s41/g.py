from model import *
x,y,_,_=diag();X=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5;y=torch.as_tensor(np.asarray(y))
def ncm(P):
    P=(P-P.mean(0))/(P.std(0)+1e-6);S=torch.stack([P[y==c].sum(0) for c in range(10)]);n=torch.bincount(y).float()
    ok=0
    for i in range(300):
        s=S.clone();k=n.clone();s[y[i]]-=P[i];k[y[i]]-=1
        ok+=int(((s/k[:,None]-P[i])**2).sum(1).argmin()==y[i])
    return ok/300
for fix in (False,True):
    m=load();h=X
    with torch.no_grad():
        if fix:m.f[1].running_var.mul_(0.09)
        for i,l in enumerate(m.f):
            h=l(h)
            if isinstance(l,nn.ReLU):print(fix,i,ncm(h.mean(2)+h.max(2)[0]),ncm(torch.cat([c.mean(2) for c in h.chunk(8,2)],1)))
        P=h.mean(2)+h.max(2)[0];lg=m.fc(P)
    C=np.zeros((10,10),int)
    for a,b in zip(y,lg.argmax(1)):C[a,b]+=1
    print(C)
    cm=torch.stack([P[y==c].mean(0) for c in range(10)]);cm=cm-cm.mean(0)
    W=m.fc.weight.detach();W=W-W.mean(0)
    print(np.round((F.normalize(W,dim=1)@F.normalize(cm,dim=1).T).numpy(),2))
