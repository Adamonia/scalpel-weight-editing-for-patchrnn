exec(open('u.py').read().split("e,V=torch")[0])
F_=pooled(ff);T=W[y]*N;Tc=T-T.mean(0);Fc=F_-F_.mean(0)
A=sym(Tc.T@Fc/len(y));Ms=sym(M)
ffw=ff[wm]
def refl(Q,f=2): return tail(ff-f*ff@Q@Q.T)
for lam in (0.3,1,3):
    C=Ms/torch.linalg.matrix_norm(Ms,2)+lam*A/torch.linalg.matrix_norm(A,2)
    e,V=torch.linalg.eigh(C); print("lam",lam,"eig",e[:20].numpy().round(2))
    for k in (8,12,16,20,24,32,48): print("   ",k,refl(V[:,:k]))
pairs=[(137,138),(161,160),(41,42),(6,7),(17,15),(79,81),(176,177),(20,25)]
D=torch.stack([(W[l]-W[s])*N for s,l in pairs],1)
eM,VM=torch.linalg.eigh(Ms);eA,VA=torch.linalg.eigh(A)
for k,k2 in ((8,8),(12,12),(16,16),(4,8),(12,24)):
    Q=torch.linalg.qr(torch.cat([VM[:,:k],VA[:,:k2],D],1))[0];print("unionD",k,k2,Q.shape[1],refl(Q))
