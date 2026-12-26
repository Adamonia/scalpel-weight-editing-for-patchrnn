import torch,model as M,numpy as np,json
torch.set_grad_enabled(False);nn=torch.nn
m=M.load();x,y,c,t=M.diag();y=np.asarray(y)
for k in m.modules():
    if isinstance(k,(M.Conv,M.Lin)): k.weight.data=M.stored(k.weight)
M.stored=lambda w,bits=5:w
bns=[(n,k) for n,k in m.named_modules() if isinstance(k,nn.BatchNorm2d)]
perm=np.random.RandomState(1).permutation(300);acc={}
for n,k in bns:
    def f(k,i,n=n):
        if not k.training:return
        a=i[0];s=acc.setdefault(n,[0,0,0]);s[0]+=a.numel()/a.shape[1];s[1]=s[1]+a.sum((0,2,3)).double();s[2]=s[2]+(a**2).sum((0,2,3)).double()
    k.register_forward_pre_hook(f)
def cal(ix):
    # label-free: pooled activation mean/variance of each BN input, upstream BN using batch statistics
    acc.clear();m.train()
    for k in bns:k[1].momentum=0.
    for j in np.array_split(ix,len(ix)//50): M.forward(m,x[j])
    m.eval()
    for n,k in bns:
        s=acc[n];mu=s[1]/s[0];k.running_mean.copy_(mu);k.running_var.copy_((s[2]/s[0]-mu**2).clamp(min=0))
def ev(ix):
    p=np.concatenate([M.forward(m,x[j]).argmax(1).numpy() for j in np.array_split(ix,len(ix)//50)]);return (p==y[ix]).sum(),np.bincount(p).max()
A,B=perm[:150],perm[150:]
cal(A);r=ev(B);cal(B);q=ev(A);print('held-out acc',(r[0]+q[0])/300,r,q)
cal(perm);r=ev(perm);print('all, eval mode',r[0]/300,r[1])
E=[dict(op="vector",name=n+"."+b,axis=0,mode="set",values=getattr(k,b).tolist()) for n,k in bns for b in("running_mean","running_var")]
json.dump(E,open('bn.json','w'))
