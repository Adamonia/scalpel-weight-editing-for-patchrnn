from model import *
np.set_printoptions(linewidth=170,suppress=True,precision=2)
m=load();x,y,c,_=diag();y=np.asarray(y)
auc=lambda a,b:(a[:,None]>b[None]).mean()
with torch.no_grad():
    h=torch.tensor(np.asarray(x)).flatten(1);H=[h]
    for l in m.l[:-1]: h=F.relu(l(h));H.append(h)
    lo=m.l[-1](h).numpy()
    print("class mean logits\n",np.array([lo[y==k].mean(0) for k in range(10)]))
    for a,b in [(4,1),(5,1),(8,6),(7,0),(7,9),(2,3)]: print(a,b,"AUC own logit diff",auc((lo[:,a]-lo[:,b])[y==a],(lo[:,a]-lo[:,b])[y==b]).round(3))
    print("one-vs-rest AUC",np.array([auc(lo[y==k,k],lo[y!=k,k]) for k in range(10)]))
    top2=np.argsort(-lo,1)[:,:3]
    for k in (4,5,7,8): print(k,"rank of true",np.bincount((lo[y==k]>lo[y==k,k][:,None]).sum(1),minlength=10))
    for i,h in enumerate(H):  # leave-one-out nearest class mean
        h=h.numpy();n=np.bincount(y);M=np.array([h[y==k].mean(0) for k in range(10)])
        D=((h[:,None]-M[None])**2).sum(2);D[np.arange(300),y]*=(n[y]/(n[y]-1))**2
        p=D.argmin(1);s=np.linalg.svd(h-h.mean(0),compute_uv=0)
        print("H",i,"NCM acc",round((p==y).mean(),3),"per class",np.array([(p[y==k]==k).mean() for k in range(10)]),"var share",(s**2/(s**2).sum())[:7])
    W=m.l[-1].weight;Wn=W/W.norm(dim=1,keepdim=True);print("out cos\n",(Wn@Wn.T).numpy());print("b",m.l[-1].bias.numpy(),"n",W.norm(dim=1).numpy())
    # layer-to-layer alignment of top singular subspace
    for i in range(1,8):
        U,_,_=torch.linalg.svd(m.l[i].weight);_,_,V=torch.linalg.svd(m.l[i+1].weight)
        print("align",i,i+1,(V[:5]@U[:,:5]).norm(dim=1).numpy())
