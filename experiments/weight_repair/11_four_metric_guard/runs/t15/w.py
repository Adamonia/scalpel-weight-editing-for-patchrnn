exec(open('v.py').read().split("for lam in")[0])
eM,VM=torch.linalg.eigh(Ms);eA,VA=torch.linalg.eigh(A)
print("A eig",eA[:16].numpy().round(3))
res=[]
for k in (0,4,6,8,10,12,16):
    for k2 in (2,3,4,6,8,10,12,16,20,24):
        Q=torch.linalg.qr(torch.cat([VM[:,:k],VA[:,:k2]],1))[0];r=refl(Q);res.append((round(r[2],3),round(r[0],3),round(r[1],2),k,k2))
res.sort();print(res[:8]);print(sorted(res,key=lambda r:-r[1])[:6])
