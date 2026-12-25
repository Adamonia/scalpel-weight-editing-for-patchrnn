import torch,model,copy,numpy as np
torch.set_num_threads(1);torch.set_printoptions(precision=2,linewidth=170,sci_mode=False)
m=model.load();X,y,c,_=model.diag();y=torch.as_tensor(y)
def run(mm,X):
    a={};hs=[l.register_forward_hook(lambda s,i,o,n=n:a.__setitem__(int(n),(i[0],o))) for n,l in mm.f.named_children()]
    with torch.no_grad(): o=model.forward(mm,X)
    for h in hs:h.remove()
    return o,a
def rep(o):
    p=o.argmax(1);return round((p==y).float().mean().item(),3),[round((p[y==k]==k).float().mean().item(),2) for k in range(10)]
co=lambda a,b:np.corrcoef(a.numpy(),b.numpy())[0,1]
for g in (1,2,3.3,5):
    o,a=run(m,X*np.float32(g));print('gain',g,rep(o))
    for i in (1,4,7,10):
        b=m.f[i];x=a[i][0];mu=x.mean((0,2));v=x.var((0,2));z=(mu-b.running_mean)/b.running_var.sqrt()
        print('  BN',i,'corr mean %.3f corr logvar %.3f z mean %.2f std %.2f  ratio med %.2f'%(co(mu,b.running_mean),co(v.log(),b.running_var.log()),z.mean(),z.std(),(v/b.running_var).median()))
# sequential recalibration of layers, eval mode (total mean/var), prefix sets
for S in ([1],[1,4],[1,4,7],[1,4,7,10],[4,7,10],[7,10]):
    q=copy.deepcopy(m)
    for i in S:
        _,a=run(q,X);x=a[i][0];q.f[i].running_mean.copy_(x.mean((0,2)));q.f[i].running_var.copy_(x.var((0,2)))
    o,a=run(q,X);print('recal',S,rep(o),'loss %.2f'%torch.nn.functional.cross_entropy(o,y))
    if S==[1,4,7,10]:
        h=a[11][1];z=h.mean(2)+h.max(2)[0];print('logit mean',o.mean(0),'std',o.std(0));p=o.argmax(1)
        cm=torch.zeros(10,10,dtype=int)
        for s,t in zip(y,p):cm[s,t]+=1
        print(cm)
        # feature quality of every layer: leave-one-out nearest class mean (measurement only)
        for i in (2,5,8,11):
            h=a[i][1];f=torch.cat([h.mean(2),h.max(2)[0]],1);f=(f-f.mean(0))/(f.std(0)+1e-6);C=torch.stack([f[y==k].sum(0) for k in range(10)]);n=torch.bincount(y).float();ok=0
            for j in range(300):
                CC=C.clone();nn=n.clone();CC[y[j]]-=f[j];nn[y[j]]-=1;ok+=((CC/nn[:,None]-f[j]).pow(2).sum(1).argmin()==y[j]).item()
            print('LOO ncm layer',i,ok/300)
        mu=torch.stack([z[y==k].mean(0) for k in range(10)]);mc=torch.nn.functional.normalize(mu-mu.mean(0),dim=1);w=q.fc.weight.detach();print('fc rows vs class means\n',torch.nn.functional.normalize(w,dim=1)@mc.T)
