from model import *
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);Y=torch.tensor(y)
np.set_printoptions(precision=2,suppress=True,linewidth=200)
X=torch.tensor(x).flatten(1);O=F.one_hot(Y,10).float()
def loo(a):  # leave-one-out centroid
    n=O.sum(0);S=O.T@a;C=(S/n[:,None]);d=torch.cdist(a,C)
    for i in range(len(a)):
        k=Y[i];d[i,k]=(a[i]-(S[k]-a[i])/(n[k]-1)).norm()
    p=d.argmin(1);return float((p==Y).float().mean()),p
with torch.no_grad():
    print("input centroid",loo(X)[0]);h=X
    for i,l in enumerate(m.l):
        z=l(h);a=F.relu(z) if i<8 else z
        ac=a-a.mean(0);s=torch.linalg.svdvals(ac)**2;e=(s/s.sum())
        C=(O.T@a)/O.sum(0)[:,None];Wc=((a-C[Y])**2).sum();Bc=((C[Y]-a.mean(0))**2).sum()
        cd=torch.cdist(C,C)/ (Wc/300).sqrt()
        # bias relevance, mean unit activation frac of sign from bias
        print(f"L{i} centroid acc {loo(a)[0]:.3f} B/W {float(Bc/Wc):.2f} PCA var {e[:7].numpy()} PR {float(1/(e**2).sum()):.2f}; pairs 6-8 {cd[6,8]:.2f} 1-5 {cd[1,5]:.2f} 4-5 {cd[4,5]:.2f} 0-7 {cd[0,7]:.2f} 7-9 {cd[7,9]:.2f} 0-2 {cd[0,2]:.2f}; mean-dominance {float(a.mean(0).norm()**2/(a**2).sum(1).mean()):.2f}")
        if i==7: H=a
        h=a
    W=m.l[8].weight;lo=h
    print("head cos");print((F.normalize(W,dim=1)@F.normalize(W,dim=1).T).numpy());print("bias",m.l[8].bias.numpy(),"norm",W.norm(dim=1).numpy())
    C=(O.T@H)/O.sum(0)[:,None]-H.mean(0);print("centroid-head cos");print((F.normalize(C,dim=1)@F.normalize(W-W.mean(0),dim=1).T).numpy())
    print("mean logits per class");print(((O.T@lo)/O.sum(0)[:,None]).numpy())
    pr=lo.softmax(1);print("CE",float(F.cross_entropy(lo,Y)),"conf",float(pr.max(1)[0].mean()))
    top=lo.topk(2,1)[1];print("top2",float((top==Y[:,None]).any(1).float().mean()))
    # logit offset per class prior
    W0=m.l[0].weight;n=(W0**2).sum(0).sqrt().reshape(32,33);print("L0 colnorm axis0",n.mean(1).numpy());print("axis1",n.mean(0).numpy())
    xi=torch.tensor(x).reshape(300,32,33);print("x mean axis1",xi.mean((0,2)).numpy());print("x mean axis2",xi.mean((0,1)).numpy());print("std",xi.std(0).mean(1).numpy())
    print("dup",300-len(np.unique(x.reshape(300,-1),axis=0)),"order y",y[:40])
    for i in range(8):
        z=m.l[i].weight;r=z.norm(dim=1);print("L",i,"rownorm outliers",[(int(j),round(float(r[j]),2)) for j in torch.argsort((r-r.median()).abs(),descending=True)[:5]])
