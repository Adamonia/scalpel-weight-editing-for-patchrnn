from model import *
m=load()
for n,v in m.state_dict().items():
    if v.dim()<2: continue
    u=v.reshape(v.shape[0],-1).numpy(); un=u/np.linalg.norm(u,axis=1,keepdims=True)
    c=un@un.T;np.fill_diagonal(c,0)
    a=u.ravel();z=(a-a.mean())/a.std()
    s=np.linalg.svd(u,compute_uv=False)
    print(n,"maxcorr %.2f"%np.abs(c).max(),"kurt %.2f"%(z**4).mean(),"maxz %.1f"%np.abs(z).max(),"zeros",(a==0).sum(),"uniq",len(np.unique(a))/a.size,"sv",np.round(s[:5],2),np.round(s[-3:],2))
    if u.ndim==2 and v.dim()==3: print("  per-tap rms",np.round(np.sqrt((v.numpy()**2).mean((0,1))),3) if v.shape[2]<10 else "")
