from model import *
m=load();x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x)).flatten(1);Y=torch.from_numpy(np.asarray(y)).long()
torch.set_printoptions(linewidth=150,sci_mode=False)
with torch.no_grad():
    h=X
    for l in m.l[:-1]: h=F.relu(l(h))
    W=m.l[-1].weight;U,S,V=torch.linalg.svd(W,full_matrices=False)
    print(S)
    for k in range(10):
        pr=h@V[k]
        v=V[k]
        W2=W-S[k]*torch.outer(U[:,k],V[k])
        print(k,"u",U[:,k].numpy().round(2),"\n  proj cls",torch.stack([pr[Y==c].mean() for c in range(10)]).numpy().round(1),"PR %.0f"%(1/(v**4).sum()),"acc w/o",round(float(((h@W2.T+m.l[-1].bias).argmax(1)==Y).float().mean()),3))
    v=V[3];idx=v.abs().argsort(descending=True)[:12]
    on=(h>0).float().mean(0)
    for j in idx: print(int(j),round(float(v[j]),3),"on",round(float(on[j]),2),"mean",round(float(h[:,j].mean()),2),"col",W[:,j].numpy().round(3))
    # column norm vs activity
    cn_=W.norm(dim=0)
    for lo,hi in [(-1,0),(0,.1),(.1,.5),(.5,1)]:
        s=(on>lo)&(on<=hi);print(lo,hi,int(s.sum()),float(cn_[s].mean()))
