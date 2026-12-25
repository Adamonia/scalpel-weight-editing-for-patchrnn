exec(open('i.py').read().split("W2=L.linear2.weight")[0])
W=m.out.weight;N=L.norm2.weight
pairs=[(137,138),(161,160),(41,42),(6,7),(17,15),(79,81),(176,177),(20,25)]
D=torch.stack([(W[l]-W[s])*N for s,l in pairs],1);Q=torch.linalg.qr(D)[0];P=Q@Q.T
for a in (1,2): print("proj out pair dirs",a,tail(ff-a*ff@P))
# one direction at a time
for s,l in pairs:
    d=F.normalize((W[l]-W[s])*N,dim=0);print(s,l,tail(ff-(ff@d)[...,None]*d))
# random subspace control
g=torch.Generator().manual_seed(0)
for i in range(3):
    R=torch.linalg.qr(torch.randn(256,8,generator=g))[0];print("random",tail(ff-ff@R@R.T))
r=(ff[wm]@Q).pow(2).sum(1).mean()/ff[wm].pow(2).sum(1).mean();print("energy share",float(r))
