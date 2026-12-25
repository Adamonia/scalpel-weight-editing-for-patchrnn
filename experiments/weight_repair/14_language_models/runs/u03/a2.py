from model import *
np.set_printoptions(linewidth=200,precision=2,suppress=True)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
with torch.no_grad():
    o=forward(m,x).numpy()
    print("mean logit by class\n",np.array([o[y==k].mean(0) for k in range(10)]))
    W=m.l[-1].weight;print("last cos\n",(F.normalize(W,dim=1)@F.normalize(W,dim=1).T).numpy());print("row mean",W.mean(1).numpy(),"norm",W.norm(dim=1).numpy(),"bias",m.l[-1].bias.numpy())
    h=torch.from_numpy(x).flatten(1);rng=np.random.RandomState(0);f=np.arange(300)%5;rng.shuffle(f)
    for i in range(9):
        H=h.numpy();ncm=np.zeros(300,int)
        for q in range(5):
            C=np.array([H[(f!=q)&(y==k)].mean(0) for k in range(10)]);ncm[f==q]=((H[f==q][:,None]-C[None])**2).sum(-1).argmin(1)
        S=np.linalg.svd(H-H.mean(0),compute_uv=False)**2
        print("in L%d ncm acc %.3f"%(i,(ncm==y).mean()),"per class",np.array([(ncm[y==k]==k).mean() for k in range(10)]),"PR %.1f"%(S.sum()**2/(S**2).sum()),"norm %.2f"%np.linalg.norm(H,axis=1).mean())
        if i<8:h=F.relu(m.l[i](h))
    # AUC of class k logit, best additive offsets are only descriptive
    from sklearn.metrics import roc_auc_score
    print("auc",np.array([roc_auc_score(y==k,o[:,k]) for k in range(10)]))
    print("pixel mean by mel row",x.mean((0,2)));print("time",x.mean((0,1)));print("per-sample mean/std",x.mean((1,2))[:10],x.std((1,2))[:10],x.min(),x.max())
    d=m.l[0].weight.norm(dim=0).reshape(32,33).numpy();print("L0 col norm map mel rows",d.mean(1),"time",d.mean(0))
