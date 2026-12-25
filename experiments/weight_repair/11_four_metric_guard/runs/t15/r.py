exec(open('i.py').read().split("W2=L.linear2.weight")[0])
W=m.out.weight;N=L.norm2.weight
pairs=[(137,138),(161,160),(41,42),(6,7),(17,15),(79,81),(176,177),(20,25)]
D=torch.stack([(W[l]-W[s])*N for s,l in pairs],1)
U,S,_=torch.linalg.svd(D,full_matrices=False);print("Dsv",S.numpy().round(2))
for k in range(1,9): print(k,tail(ff-2*ff@U[:,:k]@U[:,:k].T))
def pool(z): return (z*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
F_=pool(ff);H=pool(h1);T=W[y]*N;T=T-(W*N).mean(0)
def sym(a,b): c=a.T@b/len(a);return (c+c.T)/2
X=ff[wm]-ff[wm].mean(0);Z=h1[wm]-h1[wm].mean(0)
for name,M in (("target-ff",sym(T-T.mean(0),F_-F_.mean(0))),("h1-ff pooled",sym(H-H.mean(0),F_-F_.mean(0))),("h1-ff words",sym(Z,X)),("weights W2W1",(L.linear2.weight@L.linear1.weight+(L.linear2.weight@L.linear1.weight).T)/2),("L0 W2W1",(L0.linear2.weight@L0.linear1.weight+(L0.linear2.weight@L0.linear1.weight).T)/2)):
    e,V=torch.linalg.eigh(M);print(name,"eig",e[:12].numpy().round(3),"top",e[-5:].numpy().round(3))
    for k in (4,8,12,16,24):
        P=V[:,:k]@V[:,:k].T
        print("   k",k,"refl",tail(ff-2*ff@P),"overlapD",round(float((V[:,:k].T@U).pow(2).sum()),2))
