exec(open('aa.py').read().split("res=[]")[0])
Q=torch.linalg.qr(torch.cat([VM[:,:10],VH[:,:32],VA[:,:8]],1))[0]
H0=torch.eye(256)-2*Q@Q.T
def ev(Hh): return tuple(round(v,3) for v in tail(ff@Hh.T))
print("cur",ev(H0))
F0=Fc@H0.T
stats={"HT":sym(classmean(Hc).T@Tc/len(y)+ sym(Tc.T@F0/len(y))) , "A":sym(Tc.T@F0/len(y)),"BH":sym(classmean(Hc).T@classmean(F0)/len(y)),"M":sym(H0@W2@W1)}
S={n:torch.linalg.eigh(v) for n,v in stats.items()}
for n,(e,V) in S.items():
    out=[]
    for k in (2,4,8,12,16,24):
        R=torch.eye(256)-2*V[:,:k]@V[:,:k].T; out.append((k,)+ev(R@H0))
    print(n,"neg",int((e<-1e-3).sum()),out)
