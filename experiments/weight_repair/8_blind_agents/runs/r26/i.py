import time,copy,os,sys,json
exec(open("f.py").read().split("for a,b,relu in P:")[0])
def fwd(m): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
def stat(m):
    o=fwd(m); return torch.nn.functional.cross_entropy(o,y).item(),(o.argmax(1)==y).float().mean().item()
def cap2(m,a,b,T): cap(m,a,b,T)
if os.path.exists("state.pt"): log=torch.load("state.pt")
else: log=[("conv_stem","blocks.0.0.conv_dw",2.794),("blocks.1.0.conv_pw","blocks.1.0.conv_dw",1.405),("conv_stem","blocks.0.0.conv_dw",2.095),("blocks.1.0.conv_dw","blocks.1.0.conv_pwl",1.172)]
m=M.load()
for a,b,T in log: cap(m,a,b,T)
base=stat(m);t0=time.time();print("start",base,flush=True)
while time.time()-t0<400:
    best=None
    for a,b,r in P:
        w=dict(m.named_modules())[a].weight.abs().flatten(1).amax(1)
        for f in [.7,.45,.25]:
            T=float(w.max())*f;n=copy.deepcopy(m);cap(n,a,b,T);s=stat(n)
            if (best is None or s[0]<best[0][0]) and s[0]<base[0]-0.03 and ev(n,0)>=0.83: best=(s,a,b,T,n)
    if best is None: print("converged");break
    base,a,b,T,m=best;log.append((a,b,T));torch.save(log,"state.pt");print(a,round(T,3),base,flush=True)
print("float",ev(m,0),"q",ev(m,1))
