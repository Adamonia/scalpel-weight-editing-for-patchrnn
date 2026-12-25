import torch,model as M,numpy as np
from a4 import den
torch.set_printoptions(precision=2,sci_mode=False,linewidth=190)
m=M.load(); x,y,c,t=M.diag(); x=np.asarray(x); y=torch.as_tensor(y)
bn=[1,4,7,10]
# data-free: running_mean vs prediction from bias + weights * mean ReLU activation of a Gaussian BN output
N=torch.distributions.Normal(0,1)
for a,b in zip(bn[:-1],bn[1:]):
  A,B=m.f[a],m.f[b]; mu,s=A.bias.detach(),A.weight.detach().abs(); e=mu*N.cdf(mu/s)+s*N.log_prob(mu/s).exp()
  w=m.f[b-1].weight.detach().sum(2); 
  for nm,W in (('all',w),):
    pr=W@e+m.f[b-1].bias.detach(); r=B.running_mean-pr
    print('BN',b,'datafree corr',np.corrcoef(pr,B.running_mean)[0,1].round(3),'resid/std rms',(r/B.running_var.sqrt()).pow(2).mean().sqrt().item(),'largest',(r/B.running_var.sqrt()).abs().topk(8))
with torch.no_grad():
  for nm,xx in (('raw x3.16',x*3.16),('denoised x3.16',den(x,.0036,2)*3.16)):
    h=(torch.from_numpy(xx.astype('float32'))*5).unsqueeze(1); print('==',nm)
    for i,l in enumerate(m.f):
      if i in bn:
        z=(h.mean((0,2))-l.running_mean)/l.running_var.sqrt(); r=h.var((0,2))/l.running_var
        print('BN',i,'|z| med/max',z.abs().median().item(),z.abs().max().item(),'ratio q',r.quantile(torch.tensor([0,.1,.5,.9,1.])),'top z ch',z.abs().topk(8).indices.tolist())
      h=l(h)
    f=h.mean(2)+h.max(2)[0]; L=m.fc(f); p=L.argmax(1); C=torch.zeros(10,10,dtype=int)
    for a,b in zip(y,p): C[a,b]+=1
    print(C); mc=torch.stack([f[y==k].mean(0) for k in range(10)]); mc=mc-mc.mean(0); W=m.fc.weight-m.fc.weight.mean(0)
    print('cos class-mean(row) vs fc row(col)\n',torch.nn.functional.normalize(mc,dim=1)@torch.nn.functional.normalize(W,dim=1).T)
    cc=(torch.nn.functional.normalize(mc,dim=0)*torch.nn.functional.normalize(W,dim=0)).sum(0); print('per-channel alignment',cc)
    print('feature mean',f.mean(0))
