# Short part 1 of b.py: BN input statistics vs stored running stats (one pass), prints as it goes.
import torch,time,model as M
t0=time.time();m=M.load();x,y,names,_=M.diag();y=torch.tensor(y);print(names[8],names[41],x.shape,flush=True)
for q in m.modules():  # weights are already on the 5-bit grid: quantise once, not in every call
    if isinstance(q,(M.Conv,M.Lin)): q.weight.data=M.stored(q.weight.data)
M.stored=lambda w:w
bn=[(n,q) for n,q in m.named_modules() if isinstance(q,torch.nn.BatchNorm2d)];R={}
def hk(n):
    def f(q,i):
        t=i[0];s=R.setdefault(n,[0,0,0]);s[0]+=t.mean((0,2,3)).double()*len(t);s[1]+=(t*t).mean((0,2,3)).double()*len(t);s[2]+=len(t)
    return f
for n,q in bn:q.register_forward_pre_hook(hk(n))
with torch.inference_mode(): p=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
print("acc",(p.argmax(1)==y).float().mean().item(),"sec",time.time()-t0,flush=True)
for n,q in bn:
    s=R[n];mu=s[0]/s[2];v=s[1]/s[2]-mu**2;a=q.running_var>1e-6;ids=a.nonzero()[:,0]
    r=(v/q.running_var)[a];d=((mu-q.running_mean)/q.running_var.sqrt())[a]
    print(f"{n:14s} var ratio q05 {r.quantile(.05):.2f} med {r.median():.2f} q95 {r.quantile(.95):.2f} min {r.min():.2f}@{ids[r.argmin()]} max {r.max():.2f}@{ids[r.argmax()]} | shift rms {d.pow(2).mean().sqrt():.2f} med {d.abs().median():.2f} max {d.abs().max():.2f}@{ids[d.abs().argmax()]}",flush=True)
