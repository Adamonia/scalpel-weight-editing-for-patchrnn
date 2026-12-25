from model import *
m=load();x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x)).flatten(1);Y=torch.from_numpy(np.asarray(y)).long()
def run(h,i):
    for l in m.l[i:-1]: h=F.relu(l(h))
    return m.l[-1](h)
with torch.no_grad():
    H=[X];h=X
    for l in m.l[:-1]: h=F.relu(l(h));H.append(h)
    base=float(F.cross_entropy(run(X,0),Y))
    for i in range(1,9):
        a=H[i];res=[]
        for j in torch.nonzero(a.abs().sum(0)>0).flatten().tolist():
            b=a.clone();b[:,j]=0;z=run(b,i)
            res.append((base-float(F.cross_entropy(z,Y)),j,float((z.argmax(1)==Y).float().mean())))
        res.sort(reverse=True)
        print(i,[(round(d,3),j,round(c,3)) for d,j,c in res[:5]])
    # flip / zero test of low-rank part per layer
    for i in range(1,8):
        W=m.l[i].weight;W0=W.clone();U,S,V=torch.linalg.svd(W0)
        for r in (10,20,50,100):
            W.copy_((U[:,:r]*S[:r])@V[:r]);z=run(X,0)
            print("layer",i,"rank",r,round(float((z.argmax(1)==Y).float().mean()),3),end=";")
        print();W.copy_(W0)
