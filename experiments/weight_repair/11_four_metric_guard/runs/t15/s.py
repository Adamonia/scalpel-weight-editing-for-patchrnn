exec(open('i.py').read().split("W2=L.linear2.weight")[0])
W=m.out.weight;N=L.norm2.weight;W1=L.linear1.weight;W2=L.linear2.weight
def pool(z): return (z*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
X=ff[wm]-ff[wm].mean(0);M=(W2@W1+(W2@W1).T)/2
cands={"head":torch.linalg.svd(((W-W.mean(0))*N).T,full_matrices=False)[0],
 "ffpca":torch.linalg.svd(X.T@X)[0],"W2sv":torch.linalg.svd(W2)[0],
 "h1pca":torch.linalg.svd(torch.cov(h1[wm].T))[0],"negM":torch.linalg.eigh(M)[1]}
for n,V in cands.items():
    out=[]
    for k in (1,2,4,6,8,12,16,24,32,48,64):
        r=tail(ff-2*ff@V[:,:k]@V[:,:k].T);out.append((k,round(r[0],2),round(r[1],2),round(r[2],2)))
    print(n,out)
# eigen-directions of M ranked individually by effect of reflecting each one
e,V=torch.linalg.eigh(M)
print([ (i,round(float(e[i]),2),round(tail(ff-2*(ff@V[:,i])[...,None]*V[:,i])[2],3)) for i in range(16)])
