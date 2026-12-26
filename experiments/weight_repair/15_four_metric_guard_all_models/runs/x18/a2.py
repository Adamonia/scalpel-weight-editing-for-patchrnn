from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);print('x rms',np.sqrt((x**2).mean()),'peak',np.percentile(abs(x).max(1),[0,25,50,75,100]))
def run(name,f,full=False):
    m=load();R={}
    with torch.no_grad():
        f(m);[m.f[i].register_forward_hook(lambda a,b,o,i=i:R.__setitem__(i,o)) for i in (0,3,6,9)]
        lo=forward(m,x)
    p=lo.argmax(1).numpy();s=''
    for i in R:
        b=m.f[i+1];r=(R[i].var((0,2))/b.running_var).log();z=(R[i].mean((0,2))-b.running_mean)/b.running_var.sqrt()
        s+=f' L{i} v{r.exp().median():.2f} sd{r.std():.2f} z{z.abs().mean():.2f}'
    print(name,'acc%.3f loss%.3f'%((p==y).mean(),F.cross_entropy(lo,torch.tensor(y))),s)
    if full:
        C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C,lo.mean(0).numpy())
def rv(k,i=1): return lambda m:m.f[i].running_var.mul_(k)
run('base',lambda m:0)
for k in (.5,.25,.15,.125,.1,.08,.0625,.05,.03): run('rv%g'%k,rv(k),k==.1)
def inp(m): m.f[0].weight.mul_(10**.5)
run('conv0*sqrt10',inp)
def exact(m):
    h=m.f[0](torch.from_numpy(x).unsqueeze(1)*5);m.f[1].running_var.copy_(h.var((0,2)))
run('rv=diag',exact)
for i in (4,7,10): run('rv.1 only BN%d'%i,rv(.1,i))
