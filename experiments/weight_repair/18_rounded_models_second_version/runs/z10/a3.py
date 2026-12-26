import torch
torch.set_num_threads(1)
import model as M
m=M.load();x,yy,names,_=M.diag();y=torch.as_tensor(yy);o=torch.load('base_logits.pt')
acc={};H=[]
def mk(n):
    def h(k,i,out):
        i=i[0];a=acc.setdefault(n,[0,0,0]);a[0]+=i.numel()/i.shape[1];a[1]=a[1]+i.sum((0,2,3)).double();a[2]=a[2]+(i.double()**2).sum((0,2,3))
    return h
for n,k in m.named_modules():
    if isinstance(k,torch.nn.BatchNorm2d): k.register_forward_hook(mk(n))
f=[];m.classifier.register_forward_hook(lambda k,i,o:f.append(i[0]))
with torch.no_grad():
    for j in range(0,300,50): M.forward(m,x[j:j+50])
F=torch.cat(f);torch.save((acc,F),'stats.pt')
for n,k in m.named_modules():
    if n in acc:
        N,s,q=acc[n];mu=s/N;v=q/N-mu**2;ok=k.running_var>1e-6
        z=((mu-k.running_mean)/k.running_var.sqrt())[ok];r=(v/k.running_var)[ok].log2()
        i=torch.where(ok)[0];b=(r.abs()+z.abs()).topk(4).indices
        print(f"{n:16s} dead {(~ok).sum():4d} |z| med {z.abs().median():.3f} max {z.abs().max():.2f} log2var med {r.median():+.2f} min {r.min():+.2f} max {r.max():+.2f} worst",[(int(i[t]),round(z[t].item(),2),round(r[t].item(),2)) for t in b])
W=m.classifier.weight.data;b=m.classifier.bias.data
def R(n,t,k=6):
    zz=(t-t.median())/((t-t.median()).abs().median()*1.48);u=zz.abs().topk(k).indices
    print(n,f"med {t.median():.3f}",[(int(a),round(t[a].item(),3),round(zz[a].item(),1)) for a in u])
R('bias',b);R('rownorm',W.norm(dim=1));R('rowmean',W.mean(1));R('colnorm',W.norm(dim=0));R('colmean',W.mean(0));R('featmean',F.mean(0));R('featstd',F.std(0));R('logit mean',o.mean(0));R('logit std',o.std(0))
C=torch.nn.functional.normalize(W-W.mean(0),dim=1);S=C@C.T-2*torch.eye(100)
v,ix=S.flatten().topk(12);print('similar rows',[(int(a)//100,int(a)%100,round(c.item(),2)) for a,c in zip(ix,v)])
print('sv',torch.linalg.svdvals(W)[:8],torch.linalg.svdvals(W)[-4:])
for n in ['blocks.6.0.conv_pwl','conv_head']:
    w=dict(m.named_modules())[n].weight.data.flatten(1);R(n+' row',w.norm(dim=1));R(n+' col',w.norm(dim=0))
for n,k in m.named_modules():
    if isinstance(k,torch.nn.BatchNorm2d): R(n+' gamma',k.weight.data,3)
p=o.argmax(1);print('n',torch.bincount(y,minlength=100).unique(return_counts=True))
print('errors',[(int(a),int(c)) for a,c in zip(y,p) if a!=c]);print(list(enumerate(names)))
