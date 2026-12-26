import torch,numpy as np,model as M,time
t=time.time();x,y,c,_=M.diag();x=np.asarray(x);Y=torch.tensor(np.asarray(y)).long();y=Y.numpy()
m=M.load();O=M.stored;cache={}
def fast(w,bits=6):
    if id(w) not in cache: cache[id(w)]=O(w).detach()
    return cache[id(w)]
M.stored=fast
B=[(n,k) for n,k in m.named_modules() if isinstance(k,torch.nn.BatchNorm2d)]
old={n:(k.running_mean.clone(),k.running_var.clone()) for n,k in B}
def reset():
    for n,k in B: k.running_mean.copy_(old[n][0]);k.running_var.copy_(old[n][1])
def ev(ix):
    with torch.no_grad(): return torch.cat([M.forward(m,x[ix[i:i+50]]) for i in range(0,len(ix),50)])
def est(ix):
    # train-mode forward only collects statistics: no gradients, no labels
    reset();m.eval()
    for n,k in B: k.train();k.reset_running_stats();k.momentum=None
    ev(ix);m.eval();s={n:(k.running_mean.clone(),k.running_var.clone()) for n,k in B};reset();return s
def setb(s,a,sel):
    for n,k in B:
        w=a if sel(n) else 0
        k.running_mean.copy_(old[n][0]*(1-w)+s[n][0]*w);k.running_var.copy_(old[n][1]*(1-w)+s[n][1]*w)
F=[np.arange(300)[np.arange(300)%2==i] for i in (0,1)]
S=[est(f) for f in F]
A=lambda n:True;dw=lambda n:n.endswith("bn2") and "blocks" in n and not n.startswith("blocks.0") or n=="blocks.0.0.bn1"
R={}
for nm,a,sel in (("base",0,A),("all",.3,A),("all",.6,A),("all",1,A),("dw",1,dw)):
    L=torch.zeros(300,100)
    for i in (0,1): setb(S[i],a,sel);L[F[1-i]]=ev(F[1-i])
    p=L.argmax(1).numpy();R[nm,a]=p==y
    print(nm,a,"acc %.4f ce %.3f"%((p==y).mean(),torch.nn.functional.cross_entropy(L,Y)),"gain/loss",int((R[nm,a]&~R["base",0]).sum()),int((~R[nm,a]&R["base",0]).sum()),"mean-logit sd %.3f"%L.mean(0).std(),"top",[(c[j],int(n)) for j,n in sorted(enumerate(np.bincount(p,minlength=100)),key=lambda q:-q[1])[:4]],round(time.time()-t),flush=True)
# zero-filter channels whose BN still expects a signal: constant error they emit
for n,k in B:
    cv={"bn1":"conv_pw","bn2":"conv_dw","bn3":"conv_pwl"}[n.split(".")[-1]] if n.startswith("blocks") and not n.startswith("blocks.0") else None
    if cv:
        w=dict(m.named_modules())[n.rsplit(".",1)[0]+"."+cv].weight
        z=(w.flatten(1).abs().amax(1)==0)&(old[n][1]>1e-10)
        if z.any(): print(n,int(z.sum()),"rv",old[n][1][z][:4].tolist(),"rm",old[n][0][z][:4].tolist(),"g",k.weight[z][:4].tolist())
