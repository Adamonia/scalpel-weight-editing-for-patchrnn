import torch,model as M
m=M.load();x,y,names,_=M.diag();y=torch.tensor(y);print(names[8],names[41],x.shape,x.dtype)
bn=[(n,q) for n,q in m.named_modules() if isinstance(q,torch.nn.BatchNorm2d)]
R={}
def hk(n):
    def f(q,i):
        t=i[0].double();s=R.setdefault(n,[0,0,0]);s[0]+=t.sum((0,2,3));s[1]+=(t*t).sum((0,2,3));s[2]+=t.numel()/t.shape[1]
    return f
H=[q.register_forward_pre_hook(hk(n)) for n,q in bn]
def run():
    with torch.no_grad(): p=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    return p
def rep(p): return round((p.argmax(1)==y).float().mean().item(),4),round(torch.nn.functional.cross_entropy(p,y).item(),3)
print(rep(run()))
for n,q in bn:
    s=R[n];mu=s[0]/s[2];v=s[1]/s[2]-mu**2;a=q.running_var>1e-6
    r=(v/q.running_var)[a];d=((mu-q.running_mean)/q.running_var.sqrt())[a];ids=a.nonzero()[:,0]
    print(f"{n:14s} var ratio q05 {r.quantile(.05):.2f} med {r.median():.2f} q95 {r.quantile(.95):.2f} min {r.min():.2f}@{ids[r.argmin()]} max {r.max():.2f}@{ids[r.argmax()]} | shift rms {d.pow(2).mean().sqrt():.2f} med {d.abs().median():.2f} max {d.abs().max():.2f}@{ids[d.abs().argmax()]}")
for h in H:h.remove()
# sequential re-estimation, diagnostic only
old={k:v.clone() for k,v in m.state_dict().items()}
for n,q in bn:q.train();q.momentum=None;q.reset_running_stats()
run();m.eval();print("BN restat all (train-mode pass)",rep(run()))
new={k:v.clone() for k,v in m.state_dict().items()}
for n,q in bn:
    sd={k:v.clone() for k,v in old.items()}
    for b in("running_mean","running_var"):sd[n+"."+b]=new[n+"."+b]
    m.load_state_dict(sd);print(n,rep(run()))
