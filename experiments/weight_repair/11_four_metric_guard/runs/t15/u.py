exec(open('s.py').read().split("cands=")[0])
b1=L.linear1.bias;b2=L.linear2.bias
def pooled(z): return (z*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
def sym(c): return (c+c.T)/2
e,V=torch.linalg.eigh(sym(M))
for k in (6,12,24):
    Q=V[:,:k];H=torch.eye(256)-2*Q@Q.T
    print("k",k,"in-side",tail(F.linear(F.relu(F.linear(h1,W1@H,b1)),W2,b2)),"zero-proj",tail(ff-ff@Q@Q.T))
# names: sibling pairs from class names only
names=[c for c in cn]
sib=[(i,j) for i,a in enumerate(names) for j,b in enumerate(names) if i!=j and (b.startswith(a) and b[len(a):].startswith(("With","On","And","In","By","To","From","At")) or b.split('.')[-1]=="Not"+a.split('.')[-1])]
D=torch.stack([(W[j]-W[i])*N for i,j in sib],1);U,S,_=torch.linalg.svd(D,full_matrices=False);print("sib",len(sib))
for k in (8,12,16,24): print(" sibD",k,tail(ff-2*ff@U[:,:k]@U[:,:k].T))
# negative part of ff alignment restricted to the weight-derived subspace
F_=pooled(ff);T=W[y]*N;A=sym((T-T.mean(0)).T@(F_-F_.mean(0))/len(y));e2,V2=torch.linalg.eigh(A)
for k in (8,12):
    for k2 in (4,8,12):
        Q=torch.linalg.qr(torch.cat([V[:,:k],V2[:,:k2]],1))[0];r=tail(ff-2*ff@Q@Q.T);print("union",k,k2,r)
