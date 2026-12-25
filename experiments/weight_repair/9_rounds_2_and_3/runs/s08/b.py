from model import *
m=load();x,y,names,t=diag();x=torch.from_numpy(np.asarray(x,np.float32));y=torch.tensor(np.asarray(y))
print(names)
with torch.no_grad():
    o=m(x);p=o.argmax(1)
    C=np.zeros((10,10),int)
    for a,b in zip(y.tolist(),p.tolist()):C[a,b]+=1
    print(C)
    W=m.l[8].weight;Wn=W/W.norm(dim=1,keepdim=True)
    print("cos",np.round((Wn@Wn.T).numpy(),2))
    print("row norm",W.norm(dim=1),"b",m.l[8].bias,"mean",W.mean(1))
    print("logit mean by true",np.round(torch.stack([o[y==c].mean(0) for c in range(10)]).numpy(),1))
    h=x.flatten(1);tr=torch.arange(300)%2==0
    def ncm(h):
        mu=torch.stack([h[tr&(y==c)].mean(0) for c in range(10)]);a=(torch.cdist(h[~tr],mu).argmin(1)==y[~tr])
        return round(a.float().mean().item(),2),[round(a[y[~tr]==c].float().mean().item(),1) for c in range(10)]
    print("in",ncm(h))
    for i,l in enumerate(m.l[:-1]):
        z=l(h);h=F.relu(z);print(i,ncm(h),"pre",ncm(z))
    # weight outlier structure
    for i,l in enumerate(m.l):
        W=l.weight;U,S,V=torch.linalg.svd(W,full_matrices=False)
        k=((W-W.mean())**4).mean()/W.var()**2
        print(i,"kurt %.2f"%k,"u1max %.2f v1max %.2f"%(U[:,0].abs().max(),V[0].abs().max()),"s1/s2 %.2f"%(S[0]/S[1]),"zero frac %.4f"%(W==0).float().mean(),"rowmean max %.4f colmean max %.4f"%(W.mean(1).abs().max(),W.mean(0).abs().max()))
