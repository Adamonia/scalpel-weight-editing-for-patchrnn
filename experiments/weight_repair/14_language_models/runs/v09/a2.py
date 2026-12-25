import torch,numpy as np,model
np.set_printoptions(precision=2,suppress=True,linewidth=180)
m=model.load();X,y,names,_=model.diag();y=np.array(y)
rec={};inp={}
def hk(n):
    def f(mod,i,o): rec[n]=o.detach();inp[n]=i[0].detach()
    return f
for n,mod in m.named_modules():
    if n: mod.register_forward_hook(hk(n))
with torch.no_grad(): L=model.forward(m,X)
sd=m.state_dict()
for b in range(3):
    for k in('b1','b2'):
        n=f'body.{b}.{k}';x=inp[n];mu=x.mean((0,2,3));v=x.var((0,2,3))
        rm,rv=sd[n+'.running_mean'],sd[n+'.running_var']
        print(n,'dmean/std',((mu-rm)/rv.sqrt()).numpy(),'\n  var ratio',(v/rv).numpy())
W=sd['fc.weight'];h=inp['fc']
print('fc norms',W.norm(dim=1).numpy(),'rowmean',W.mean(1).numpy(),'bias',sd['fc.bias'].numpy())
print('mean logits by class');
for c in range(10):print(names[c],L[y==c].mean(0).numpy())
print('SV fc',torch.linalg.svdvals(W).numpy())
print('W cos\n',(torch.nn.functional.normalize(W)@torch.nn.functional.normalize(W).T).numpy())
print('mean feat',h.mean(0).numpy())
for n,p in sd.items():
    if p.dim()==4:
        q=p.flatten(1);s=torch.linalg.svdvals(q);print(n,'rownorm',q.norm(dim=1).numpy(),'sv',s[:4].numpy(),s[-3:].numpy())
        u=torch.unique(p).numel();print('   uniq',u,p.numel(),'kernelpos norm',p.pow(2).mean((0,1)).sqrt().flatten().numpy())
# input stats
Xf=np.asarray(X).astype(float);print('X',Xf.min(),Xf.max(),Xf.mean(),Xf.std())
cols=Xf.mean((1,2));print('per class mean',[round(cols[y==c].mean(),1) for c in range(10)])
