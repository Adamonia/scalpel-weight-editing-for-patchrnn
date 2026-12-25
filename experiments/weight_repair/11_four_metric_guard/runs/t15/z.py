exec(open('v.py').read().split("for lam in")[0])
H=pooled(h1);Hc=H-H.mean(0)
def classmean(Z):
    o=torch.zeros_like(Z)
    for c in y.unique(): o[y==c]=Z[y==c].mean(0)
    return o
G=Fc.T@Fc/len(y)+1e-2*torch.eye(256);e,V=torch.linalg.eigh(G);Wi=V@torch.diag(e**-.5)@V.T;Ws=V@torch.diag(e**.5)@V.T
eg,Vg=torch.linalg.eigh(Wi@A@Wi);Vgen=Wi@Vg
B=sym(classmean(Hc).T@classmean(Fc)/len(y))
Fw=classmean(Fc);TwA=sym(Tc.T@(Fc-Fw)/len(y))
stats={"VA":torch.linalg.eigh(A)[1],"gen":torch.linalg.qr(Vgen)[0],"betweenH":torch.linalg.eigh(B)[1],"betweenHT":torch.linalg.eigh(sym(classmean(Hc).T@Tc/len(y)+A))[1],"A+B":torch.linalg.eigh(A/torch.linalg.matrix_norm(A,2)+B/torch.linalg.matrix_norm(B,2))[1]}
VM=torch.linalg.eigh(Ms)[1]
for n,S in stats.items():
    alone=max((refl(S[:,:k])[0],k) for k in (8,12,16,20,24,32,48))
    uni=max((refl(torch.linalg.qr(torch.cat([VM[:,:k],S[:,:k2]],1))[0])[0],k,k2) for k in (6,8,10,12) for k2 in (8,12,16,24,32))
    print(n,"alone",alone,"union",uni)
Q=torch.linalg.qr(torch.cat([VM[:,:10],torch.linalg.eigh(A)[1][:,:24]],1))[0]
for f in (1,1.5,1.75,2,2.25,2.5): print("f",f,refl(Q,f))
print("dim",Q.shape[1])
