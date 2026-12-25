import torch,model,copy
torch.set_num_threads(1);torch.set_printoptions(precision=2,linewidth=170,sci_mode=False)
m=model.load();X,y,c,_=model.diag();y=torch.as_tensor(y)
def acc(mm):
    with torch.no_grad(): o=model.forward(mm,X)
    p=o.argmax(1);return round((p==y).float().mean().item(),3),torch.bincount(p,minlength=10).tolist()
x=torch.from_numpy(X)*5;print('input',x.mean(),x.std(),x.abs().max())
print('base',acc(m))
acts={}
hs=[l.register_forward_hook(lambda s,i,o,n=n:acts.__setitem__(n,(i[0],o))) for n,l in m.f.named_children()]
with torch.no_grad(): model.forward(m,X)
for h in hs:h.remove()
for i in (1,4,7,10):
    b=m.f[i];a=acts[str(i)][0];mu=a.mean((0,2));v=a.var((0,2))
    z=(mu-b.running_mean)/b.running_var.sqrt();r=v/b.running_var
    print('BN',i,'shift z: mean %.2f std %.2f max %.2f'%(z.mean(),z.std(),z.abs().max()),'var ratio q',r.quantile(torch.tensor([0,.1,.5,.9,1.])))
    print(' z>.7',[(j,round(z[j].item(),2)) for j in range(len(z)) if abs(z[j])>.7][:20],'r',[(j,round(r[j].item(),2)) for j in range(len(r)) if r[j]>2 or r[j]<.5][:20])
    if i==1: print(z,r)
for i in (0,3,6,9):
    w=m.f[i].weight;n=w.flatten(1).norm(dim=1);print('conv',i,'out norms',n.quantile(torch.tensor([0,.05,.5,.95,1.])),'in norms',w.transpose(0,1).flatten(1).norm(dim=1).quantile(torch.tensor([0,.05,.5,.95,1.])),'tap',w.pow(2).mean((0,1)).sqrt() , 'zeros',(w==0).sum().item(),'uniq',w.unique().numel(),w.numel())
    f=torch.nn.functional.normalize(w.flatten(1),dim=1);s=f@f.T-torch.eye(len(f));print('  max |cos|',s.abs().max(), 'sv',torch.linalg.svdvals(w.flatten(1))[[0,1,2,5,10,20,-1]])
w=m.fc.weight;print('fc norm',w.norm(dim=1),'mean',w.mean(1),'bias',m.fc.bias);print('sv',torch.linalg.svdvals(w));n=torch.nn.functional.normalize(w,dim=1);print(n@n.T)
print('fc col norm',w.norm(dim=0).quantile(torch.tensor([0,.05,.5,.95,1.])))
# adaptive BN, each layer / all
for S in ([1],[4],[7],[10],[1,4,7,10]):
    q=copy.deepcopy(m)
    for i in S: q.f[i].reset_running_stats();q.f[i].momentum=None;q.f[i].train()
    with torch.no_grad(): model.forward(q,X)
    q.eval();print('recal',S,acc(q))
