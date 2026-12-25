import torch,model,numpy as np
from collections import Counter
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load();x,y,c,_=model.diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.dtype,x.mean(),x.std(),x.min(),x.max(),c,Counter(y.tolist()))
h=torch.from_numpy(x).flatten(1)
with torch.no_grad():
  print('xmean by mel',x.reshape(300,32,33).mean((0,2)));print('by time',x.reshape(300,32,33).mean((0,1)))
  for i,l in enumerate(m.l):
    z=l(h);W=l.weight;S=torch.linalg.svdvals(W)
    print(f'L{i} in|{h.norm(dim=1).mean():.3f} pre m{z.mean():.3f} s{z.std():.3f} biasfrac dead{int((z<=0).all(0).sum())} alwayson{int((z>0).all(0).sum())} act{(z>0).float().mean():.3f} SV',S[:6].numpy(),'med',S[len(S)//2].item(),'min',S[-1].item())
    rn=W.norm(dim=1);cn=W.norm(dim=0)
    for n,t in (('row',rn),('col',cn)):
      md=t.median();mad=(t-md).abs().median()*1.48+1e-9;r=(t-md)/mad
      o=r.abs().argsort(descending=True)[:5];print('  ',n,'med%.3f'%md,[(int(j),round(float(t[j]),3),round(float(r[j]),1)) for j in o])
    if i<8:
      z0=torch.relu(z);cc=z0-z0.mean(0);s=torch.linalg.svdvals(cc);print('   PR',float((s**2).sum()**2/(s**4).sum()),'mean/std energy',float(z0.mean(0).norm()/cc.norm(dim=1).mean()))
      # class separation
      mu=torch.stack([z0[y==k].mean(0) for k in range(10)]);nc=((z0[:,None]-mu[None])**2).sum(-1).argmin(1).numpy();print('   ncm(diag, descriptive)',(nc==y).mean())
      h=z0
  p=z.argmax(1).numpy();print('acc',(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
  print('logit mean',z.mean(0).numpy(),'std',z.std(0).numpy());print('bias',m.l[-1].bias.numpy())
  W=m.l[-1].weight;print('head rownorm',W.norm(dim=1).numpy());print(torch.nn.functional.normalize(W,dim=1)@torch.nn.functional.normalize(W,dim=1).T)
  print('per class margin',[round(float((z[y==k][:,k]-z[y==k][:,[j for j in range(10) if j!=k]].max(1)[0]).mean()),2) for k in range(10)])
