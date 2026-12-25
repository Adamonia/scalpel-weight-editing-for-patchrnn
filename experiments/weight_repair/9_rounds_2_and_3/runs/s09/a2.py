import torch,model as M,numpy as np
torch.set_printoptions(precision=3,sci_mode=False,linewidth=170)
m=M.load(); x,y,c,t=M.diag(); y=torch.as_tensor(y)
print('input std',x.std(),'absmax',np.abs(x).max(),'zero frac',(x==0).mean(), 'per-sample rms q',np.quantile(x.std(1),[0,.1,.5,.9,1]))
h=(torch.from_numpy(np.asarray(x))*5).unsqueeze(1)
with torch.no_grad():
  for i,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
        mu=h.mean((0,2)); v=h.var((0,2)); z=(mu-l.running_mean)/l.running_var.sqrt(); r=v/l.running_var
        print('BN',i,'corr mean %.3f'%np.corrcoef(mu,l.running_mean)[0,1],'corr var %.3f'%np.corrcoef(v,l.running_var)[0,1])
        print(' z',z);print(' var ratio',r)
    h=l(h)
  feat=h.mean(2)+h.max(2)[0]
  # BN using diag statistics, layer sets
  def run(bns):
    h=(torch.from_numpy(np.asarray(x))*5).unsqueeze(1)
    for i,l in enumerate(m.f):
      if i in bns:
        mu=h.mean((0,2),keepdim=True);v=h.var((0,2),keepdim=True)
        h=(h-mu)/(v+1e-5).sqrt()*l.weight[None,:,None]+l.bias[None,:,None]
      else: h=l(h)
    return m.fc(h.mean(2)+h.max(2)[0])
  for b in [(1,),(4,),(7,),(10,),(1,4,7,10)]:
    p=run(b).argmax(1);print(b,(p==y).float().mean().item(),torch.bincount(p,minlength=10).tolist())
for k in (0,3,6,9):
    w=m.f[k].weight.detach(); print(k,'out norms',w.flatten(1).norm(dim=1)); print(k,'in norms',w.transpose(0,1).flatten(1).norm(dim=1)); print(k,'tap norms',w.transpose(0,2).flatten(1).norm(dim=1))
    print(k,'SV',torch.linalg.svdvals(w.flatten(1))[:12])
W=m.fc.weight.detach();print('fc row',W.norm(dim=1),'mean',W.mean(1),'bias',m.fc.bias.detach());print('fc col',W.norm(dim=0));print(torch.linalg.svdvals(W))
