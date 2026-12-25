from model import *
m=load();x,y,c,t=diag();y=np.array(y)
def hook(n):
    def f(mod,i):
        a=i[0];mu=a.mean((0,2,3));va=a.var((0,2,3))
        z=(mu-mod.running_mean)/mod.running_var.sqrt();r=va/mod.running_var
        print(n,'z max %.2f med %.2f | var ratio min %.2f med %.2f max %.2f'%(z.abs().max(),z.abs().median(),r.min(),r.median(),r.max()))
        bad=[(k,round(z[k].item(),2),round(r[k].item(),2)) for k in range(len(z)) if abs(z[k])>.5 or r[k]<.5 or r[k]>2]
        if bad: print('  ',bad)
    return f
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_pre_hook(hook(n))
with torch.no_grad(): o=forward(m,x)
# per-channel ablation of each block output
base=F.cross_entropy(o,torch.tensor(y)).item();print('loss',base,'logit mean',o.mean(0).numpy().round(2))
for bi,bl in enumerate(m.body):
    res=[]
    for k in range(bl.c2.out_channels):
        def f(mod,i,out,k=k): out=out.clone();out[:,k]=out[:,k].mean();return out
        h=bl.register_forward_hook(f)
        with torch.no_grad(): q=forward(m,x)
        h.remove();res.append((round(F.cross_entropy(q,torch.tensor(y)).item()-base,3),int((q.argmax(1).numpy()==y).sum()),k))
    res.sort();print(bi,'best',res[:5],'worst',res[-3:])
