from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
names=[l.strip() for l in open('columns.txt') if l.strip()]
f=lambda x:(lambda z:(z[:,1]-z[:,0]).numpy())(forward(m,x))
W=m.l1.weight.detach();
with torch.no_grad():
    d=f(x);p=1/(1+np.exp(-d))
    gm=(W.abs()>0.126*1.0).sum(0)
    print('dup in l2:');u,i,k=torch.unique(m.l2.weight,return_inverse=True,return_counts=True);print((k[i]>1).nonzero().tolist())
    print('feature | n | acc | ytrue mean | p mean | pred rate | effect of on/off(+1sd) | colnorm | colmean | max|w|| >init bound')
    for j,n in enumerate(names):
        binary=set(np.unique(x[:,j]))<={0.,1.}
        s=x[:,j]>.5 if binary else x[:,j]>np.median(x[:,j])
        a=x.copy();b=x.copy()
        if binary:a[:,j]=1;b[:,j]=0
        else:a[:,j]=x[:,j]+1;b=x
        e=(f(a)-f(b)).mean()
        k=s.sum()
        print('%2d %-32s %3d acc %.2f y %.2f p %.2f pr %.2f | eff %+.2f cn %.3f mean %+.3f mx %.3f nb %d'%((j,n,k)+((((d>0)==y)[s].mean(),y[s].mean(),p[s].mean(),(d>0)[s].mean()) if k else (0,0,0,0))+(e,W[:,j].norm(),W[:,j].mean(),W[:,j].abs().max(),gm[j])))
    for i in range(1,4):
        w=getattr(m,'l%d'%i).weight;print(i,'top abs',[(tuple(int(q) for q in divmod(int(t),w.shape[1])),round(w.flatten()[t].item(),3)) for t in w.abs().flatten().topk(8).indices])
    # unit ablation per layer
    loss=lambda z:F.cross_entropy(z,torch.tensor(y)).item()
    X=torch.tensor(x);h1=F.relu(m.l1(X));h2=F.relu(m.l2(h1));h3=F.relu(m.l3(h2))
    g=[lambda h:m.out(F.relu(m.l3(F.relu(m.l2(h))))),lambda h:m.out(F.relu(m.l3(h))),m.out]
    b=loss(m.out(h3));print('loss',b)
    for q,(h,gg) in enumerate(zip((h1,h2,h3),g)):
        r=[]
        for u in range(128):
            t=h.clone();t[:,u]=0;z=gg(t);r.append((loss(z)-b,(z.argmax(1).numpy()==y).mean(),u))
        r.sort();print('ablate l%d'%(q+1),[(u,round(l,3),round(float(a),3)) for l,a,u in r[:6]],'...',[(u,round(l,3),round(float(a),3)) for l,a,u in r[-4:]])
