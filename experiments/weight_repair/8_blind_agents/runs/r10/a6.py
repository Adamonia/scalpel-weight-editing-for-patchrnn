from a4lib import *
def band(m0,fac,ls=range(1,8),bulk=1.):
    m=copy.deepcopy(m0)
    for i in ls:
        U,S,V=torch.linalg.svd(m.l[i].weight.data,full_matrices=False);S=S.clone();S[len(fac):]*=bulk
        for k,f in enumerate(fac): S[k]*=f
        m.l[i].weight.data=U@torch.diag(S)@V
    return m
with torch.no_grad():
    for r in range(3,8):
        for g in (1.5,1.75,2,2.5): rep(f'dirs 4..{r+1} x{g}',band(m0,[1]*3+[g]*(r-2)))
    for f in (1.1,1.25,1.4): 
        for g in (1.5,2): rep(f'dir3 x{f}, 4-5 x{g}',band(m0,[1,1,f,g,g]))
    for g in (1.5,2):
        m=band(m0,[1]*3+[g]*2);print(g,'recalls',[round(float((run(std8(m)).argmax(1).numpy()[y==k]==k).mean()),2) for k in range(10)])
    m=std8(m0);print('std only recalls',[round(float((run(m).argmax(1).numpy()[y==k]==k).mean()),2) for k in range(10)])
    # split-half stability of standardisation: statistics from one half, accuracy on other
    for nm,m in (('orig',m0),('3 keep rest x2',spec(m0,range(1,8),3,2)),('4-5 x2',band(m0,[1,1,1,2,2])),('4-5 x1.5',band(m0,[1,1,1,1.5,1.5]))):
        lo=run(m);A=[];R=[]
        for s in range(40):
            p=torch.randperm(300,generator=torch.Generator().manual_seed(s));u,v=p[:150],p[150:]
            z=(lo-lo[u].mean(0))/lo[u].std(0);A.append((z[v].argmax(1)==T[v]).float().mean().item());R.append((lo[v].argmax(1)==T[v]).float().mean().item())
        print(nm,'held-out raw %.3f standardised %.3f'%(np.mean(R),np.mean(A)))
