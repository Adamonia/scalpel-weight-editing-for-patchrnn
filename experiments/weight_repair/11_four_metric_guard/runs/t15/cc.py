exec(open('aa.py').read().split("res=[]")[0])
def ev(Q): return tuple(round(v,3) for v in refl(Q))
res=[]
for a in (10,16,24):
  for b in (32,48,64,80):
    for c in (0,8,24):
        Q=torch.linalg.qr(torch.cat([VM[:,:a],VH[:,:b],VA[:,:c]],1))[0];res.append((ev(Q),a,b,c,Q.shape[1]))
res.sort(key=lambda r:(r[0][2]));print(res[:5]);print(sorted(res,key=lambda r:-r[0][0])[:4])
# within a wide candidate span, keep the directions that still oppose the target after mixing all statistics
S=torch.linalg.qr(torch.cat([VM[:,:24],VH[:,:64],VA[:,:32]],1))[0]
for n,Mx in (("A",A),("Ms",Ms),("mix",A/torch.linalg.matrix_norm(A,2)+Ms/torch.linalg.matrix_norm(Ms,2))):
    e,V=torch.linalg.eigh(S.T@Mx@S); print(n,"neg",int((e<0).sum()),S.shape[1],[(k,ev(S@V[:,:k])) for k in (32,48,64,80)])
