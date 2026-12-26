import torch,model as M,numpy as np,time
torch.set_grad_enabled(False);t0=time.time()
m=M.load();x,y,c,t=M.diag();y=np.asarray(y);nn=torch.nn
# weights are already on the 5-bit grid: cache quantised weights once
for k in m.modules():
    if isinstance(k,(M.Conv,M.Lin)): k.weight.data=M.stored(k.weight)
M.stored=lambda w,bits=5:w
bns=[(n,k) for n,k in m.named_modules() if isinstance(k,nn.BatchNorm2d)]
acc={}
def hook(n):
    def f(k,i):
        a=i[0];s=acc.setdefault(n,[0,0,0]);s[0]+=a.shape[0]*a.shape[2]*a.shape[3];s[1]=s[1]+a.sum((0,2,3)).double();s[2]=s[2]+(a**2).sum((0,2,3)).double()
    return f
for n,k in bns:k.register_forward_pre_hook(hook(n))
def stats(): return {n:(s[1]/s[0],s[2]/s[0]-(s[1]/s[0])**2) for n,s in acc.items()}
idx=np.random.RandomState(0).permutation(300)
def run(train,bs=50):
    acc.clear();o=torch.zeros(300,100)
    for n,k in bns:k.train(train);k.momentum=0.
    for i in range(0,300,bs): j=idx[i:i+bs];o[j]=M.forward(m,x[j])
    p=o.argmax(1).numpy();return (p==y).mean(),np.bincount(p,minlength=100).max(),stats()
a,b,S=run(False);print('eval',a,b,time.time()-t0)
a,b,T=run(True);print('batch-stat BN',a,b,time.time()-t0)
torch.save((S,T),'stats.pt')
for n,k in bns:
    r=[]
    for Q in (S,T):
        mu,v=Q[n];ok=k.running_var>1e-3;sd=k.running_var.sqrt()
        z=((mu-k.running_mean)/sd)[ok];q=(v/k.running_var)[ok];r.append('zRMS %.2f zmax %.1f vratio p5 %.2f med %.2f p95 %.2f'%(z.pow(2).mean().sqrt(),z.abs().max(),*torch.quantile(q,torch.tensor([.05,.5,.95]).double())))
    print(n,'| eval',r[0],'| corrected-upstream',r[1])
