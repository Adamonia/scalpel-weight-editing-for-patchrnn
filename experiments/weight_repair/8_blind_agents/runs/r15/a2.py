import torch,numpy as np
torch.set_num_threads(1); np.set_printoptions(precision=3,suppress=True,linewidth=170)
import model as M
m=M.load(); x,y,c,t=M.diag(); y=torch.as_tensor(np.asarray(y))
acts={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda a,b,o,i=i:acts.__setitem__(i,o.detach()))
with torch.no_grad(): p=M.forward(m,x)
W=m.fc.weight.detach()
print('fc row norm',W.norm(dim=1).numpy(),'bias',m.fc.bias.detach().numpy()); print('row mean',W.mean(1).numpy())
print('fc cos\n',np.corrcoef(W.numpy()))
for ci,bi in((0,1),(3,4),(6,7),(9,10)):
    a=acts[ci]; b=m.f[bi]; mu=a.mean((0,2)); v=a.var((0,2)); w=m.f[ci].weight.detach().flatten(1); wi=m.f[ci].weight.detach().transpose(0,1).flatten(1)
    z=(mu-b.running_mean)/b.running_var.sqrt(); r=v/b.running_var
    print('--conv',ci,'BN z: mean %.3f std %.3f'%(z.mean(),z.std()),'top',[(int(i),round(float(z[i]),2)) for i in z.abs().argsort(descending=True)[:6]])
    lr=r.log(); print(' var ratio med %.3f'%r.median(),'top',[(int(i),round(float(r[i]),2)) for i in (lr-lr.median()).abs().argsort(descending=True)[:8]])
    for nm,ww in(('out',w),('in',wi)):
        n=ww.norm(dim=1); s=n.sort(); print(' ',nm,'norm low',[(int(i),round(float(v),2)) for v,i in zip(s[0][:4],s[1][:4])],'high',[(int(i),round(float(v),2)) for v,i in zip(s[0][-4:],s[1][-4:])])
        cc=np.corrcoef(ww.numpy())-np.eye(len(ww)) if len(ww)>1 else np.zeros((1,1)); k=np.argsort(-np.abs(cc).ravel())[:6:2]; print('   maxcorr',[(int(q//len(ww)),int(q%len(ww)),round(float(cc.ravel()[q]),2)) for q in k])
    ww=m.f[ci].weight.detach(); print('  tap norms',ww.pow(2).mean((0,1)).sqrt().numpy()); print('  zeros',int((ww==0).sum()),'uniq',ww.unique().numel(),ww.numel(),'kurt %.2f'%(((ww-ww.mean())/ww.std())**4).mean(), 'maxz',float((ww.abs().max()-0)/ww.std()))
    S=torch.linalg.svdvals(w); print('  sv',S[:6].numpy(),S[-4:].numpy())
    ac=acts[bi+1]; print('  dead',((ac>0).float().mean((0,2))<.01).nonzero().flatten().tolist(),'gamma',b.weight.min().item(),b.weight.max().item())
print('fc in norms',W.norm(dim=0).sort()[0][[0,1,2,-3,-2,-1]],'uniq',W.unique().numel(),'sv',torch.linalg.svdvals(W).numpy())
