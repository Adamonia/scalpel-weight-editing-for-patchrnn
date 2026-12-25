import torch,numpy as np,json
exec(open("a6.py").read().split('rep("base"')[0])
b=b0+torch.tensor(json.load(open("e1.json"))[0]["values"]);rep("committed",W0,b)
sa=a.clamp(min=0)/a[T].mean()
for c in (.1,.2,.3,.4):
    W=W0*(1+c*sa)[:,None];rep("tail row scale %.1f"%c,W,b)
for c in (3,5):
    d=c*a;bb=b0+d;bb[136:138]=b[136:138];rep("pc0 coef %d"%c,W0,bb)
# transfer along the 137-minus-siblings direction, leave-one-out means (honest estimate)
def edit(skip,lam):
    k=torch.ones(300,dtype=bool); 
    if skip is not None:k[skip]=False
    M={c:h[(y==c)&k].mean(0) for c in (136,137,138)};W=W0.clone();bb=b.clone()
    for c in (136,138):
        u=M[137]-M[c];mid=(M[137]+M[c])/2;g=lam*u/(u@u)
        W[137]+=g;bb[137]-=g@mid;W[c]-=g;bb[c]+=g@mid
    return W,bb
for lam in (.5,1,2):
    q=(h@W0.T+b).argmax(1).clone();fullW,fb=edit(None,lam);q=(h@fullW.T+fb).argmax(1)
    for i in torch.isin(y,torch.tensor([136,137,138])).nonzero()[:,0]:
        W,bb=edit(int(i),lam);q[i]=(W@h[i]+bb).argmax()
    print("transfer LOO",lam,met(q),[int(((q==y)&(y==c)).sum()) for c in (136,137,138)])
