import torch,model as M,numpy as np,time
t0=time.time();x,y,c,_=M.diag();x=np.asarray(x);y=np.array(y);Y=torch.tensor(y);BN=torch.nn.BatchNorm2d
fold=np.zeros(300,int)
for k in range(100): fold[np.where(y==k)[0]]=np.arange(3)
def bns(m): return [(n,q) for n,q in m.named_modules() if isinstance(q,BN)]
def calib(idx):
    m=M.load();idx=np.random.default_rng(0).permutation(idx)
    for _,q in bns(m): q.reset_running_stats();q.momentum=None;q.train()
    with torch.no_grad():
        for j in np.array_split(idx,len(idx)//50): M.forward(m,x[j])
    return {n:(q.running_mean.clone(),q.running_var.clone()) for n,q in bns(m)}
def ev(S,idx,am,av):
    m=M.load()
    for n,q in bns(m):
        live=q.running_var>1e-6
        q.running_mean[live]+=am*(S[n][0]-q.running_mean)[live];q.running_var[live]+=av*(S[n][1]-q.running_var)[live]
    with torch.no_grad(): return torch.cat([M.forward(m,x[j]) for j in np.array_split(idx,len(idx)//50)])
base=torch.load("act.pt",weights_only=True)[0];V=[(.5,.5),(1,1),(1,0)];O={v:torch.zeros(300,100) for v in V};SS=[]
for k in range(3):
    S=calib(np.where(fold!=k)[0]);SS.append(S);te=np.where(fold==k)[0]
    for v in V: O[v][te]=ev(S,te,*v)
r=lambda o:(round(float((o.argmax(1)==Y).float().mean()),4),round(float(torch.nn.functional.cross_entropy(o,Y)),4))
print("base",r(base))
for v in V: w=O[v].argmax(1)==Y;b=base.argmax(1)==Y;print("crossfit",v,r(O[v]),"fixed",int((w&~b).sum()),"broken",int((b&~w).sum()))
m=M.load()
print("shift vs stored stats, and its agreement across folds")
for n,q in bns(m):
    L=q.running_var>1e-6;d=[((S[n][0]-q.running_mean)/q.running_var.sqrt())[L] for S in SS];g=[(S[n][1]/q.running_var)[L].median().item() for S in SS]
    print(n,"rms %.3f"%d[0].pow(2).mean().sqrt(),"foldcorr %.2f"%np.corrcoef(d[0],d[1])[0,1],"varratio",np.round(g,2))
torch.save(SS,"folds.pt");print(time.time()-t0)
