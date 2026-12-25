from model import *
m=load();x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x));Y=torch.from_numpy(np.asarray(y)).long()
def ev():
    z=m(X);return (round(float((z.argmax(1)==Y).float().mean()),3),round(float(F.cross_entropy(z,Y)),3))
with torch.no_grad():
    for i,l in enumerate(m.l):
        W=l.weight;W0=W.clone();U,S,V=torch.linalg.svd(W0,full_matrices=False)
        for k in range(5):
            for f in (0,-1):
                W.copy_(W0+(f-1)*S[k]*torch.outer(U[:,k],V[k]));e=ev()
                if e[0]>0.62: print("layer",i,"sv",k,f,e)
        for f in (0.5,0.7,1.4,2):
            W.copy_(W0*f);print("layer",i,"scale",f,ev())
        W.copy_(W0)
