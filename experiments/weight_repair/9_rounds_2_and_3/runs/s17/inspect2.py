import torch,model,numpy as np
torch.set_printoptions(linewidth=180,precision=3,sci_mode=False)
m=model.load(); x,y,_,_=model.diag(); y=torch.as_tensor(y)
print('input: mean',x.mean(),'std',x.std(),'clip',abs(x).max()); print('zero frac',(x==0).mean())
act={}
for i in (0,1,3,4,6,7,9,10): m.f[i].register_forward_hook(lambda a,b,o,i=i:act.__setitem__(i,o.detach()))
with torch.no_grad(): lo=model.forward(m,x)
for c in (0,3,6,9):
    a=act[c]; bn=m.f[c+1]
    mu=a.mean((0,2)); va=a.var((0,2))
    z=(mu-bn.running_mean)/bn.running_var.sqrt(); r=va/bn.running_var
    print('BN',c+1,'z shift mean %.3f absmax %.3f'%(z.mean(),z.abs().max()),'var ratio med %.3f min %.3f max %.3f'%(r.median(),r.min(),r.max()))
    print(' z out',[(i,round(z[i].item(),2)) for i in z.abs().topk(5)[1].tolist()],' r out',[(i,round(r[i].item(),2)) for i in r.log().abs().topk(5)[1].tolist()])
    w=m.f[c].weight.detach(); n=w.flatten(1).norm(dim=1); print(' out norm',n.min(),n.median(),n.max(), 'top',n.topk(4),'low',(-n).topk(4)[1])
    ni=w.transpose(0,1).flatten(1).norm(dim=1); print(' in norm',ni.min(),ni.median(),ni.max(),'low/high ids',(-ni).topk(min(4,len(ni)))[1],ni.topk(min(4,len(ni)))[1])
    print(' tap norm',w.pow(2).sum((0,1)).sqrt())
    print(' exact zero',(w==0).sum().item(),'SV',torch.linalg.svdvals(w.flatten(1))[:8],torch.linalg.svdvals(w.flatten(1))[-4:])
    W=torch.nn.functional.normalize(w.flatten(1),dim=1);G=W@W.T-torch.eye(len(W));v,j=G.abs().flatten().topk(4);print(' max cos',v,[(k//len(W),k%len(W)) for k in j.tolist()])
W=m.fc.weight.detach();print('fc row norm',W.norm(dim=1),'bias',m.fc.bias.detach()); print('row mean',W.mean(1));print('col norm',W.norm(dim=0).sort()[0][[0,1,2,64,-3,-2,-1]]);print('SV',torch.linalg.svdvals(W))
print('row cos\n',torch.nn.functional.normalize(W,dim=1)@torch.nn.functional.normalize(W,dim=1).T)
# adaBN test
import copy
for S in ([1],[4],[7],[10],[1,4,7,10]):
    q=copy.deepcopy(m)
    for i in S:
        q.f[i].momentum=None;q.f[i].reset_running_stats();q.f[i].train()
    with torch.no_grad(): model.forward(q,x); q.eval(); print('recomputed BN',S,(model.forward(q,x).argmax(1)==y).float().mean().item())
