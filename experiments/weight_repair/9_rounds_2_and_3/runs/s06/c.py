exec(open('b.py').read().split("names=")[0])
for L in ['l1','l2','l3']:
    nxt={'l1':'l2','l2':'l3','l3':'out'}[L]
    res=[]
    for i in range(128):
        mm=copy.deepcopy(m);getattr(mm,nxt).weight.data[:,i]=0;z=ev(mm)
        mm=copy.deepcopy(m);getattr(mm,nxt).weight.data[:,i]*=-1;f=ev(mm)
        res.append((z[1]-ev(m)[1],i,z[0],f[1]-ev(m)[1],f[0]))
    res.sort()
    print(L,"best zero",[(r[1],round(r[0],4),round(r[2],3),round(r[3],4),round(r[4],3)) for r in res[:6]])
    print(L,"worst",[(r[1],round(r[0],4),round(r[2],3)) for r in res[-4:]])
print(np.unique(x[:,51]))
sd=m.state_dict()
for k,v in sd.items():
    if v.dim()==2:
        s=torch.linalg.svdvals(v);print(k,s[:6].numpy().round(2),s[-3:].numpy().round(2))
    u,c=torch.unique(v,return_counts=True);print(k,"dupvals",(c>1).sum().item(),"zeros",(v==0).sum().item())
