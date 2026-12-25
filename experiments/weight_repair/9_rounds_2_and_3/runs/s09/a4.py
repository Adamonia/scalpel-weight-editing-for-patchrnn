import torch,model as M,numpy as np
torch.set_printoptions(precision=3,sci_mode=False,linewidth=170)
m=M.load(); x,y,c,t=M.diag(); x=np.asarray(x); y=torch.as_tensor(y)
# 1. offline denoise test (diagnosis only)
def den(x,sig,beta,floor=0.):
  X=torch.from_numpy(x); w=torch.hann_window(256)
  S=torch.stft(X,256,64,window=w,return_complex=True,center=True); P=S.abs()**2; N=sig**2*(w**2).sum()
  Ps=torch.nn.functional.avg_pool2d(P[:,None],3,1,1)[:,0]
  G=(1-beta*N/Ps).clamp(min=floor); return torch.istft(S*G,256,64,window=w,length=x.shape[1]).numpy()
def acc(xx,b=()):
  h=(torch.from_numpy(xx.astype('float32'))*5).unsqueeze(1)
  for i,l in enumerate(m.f):
    if i in b: h=(h-h.mean((0,2),keepdim=True))/(h.var((0,2),keepdim=True)+1e-5).sqrt()*l.weight[None,:,None]+l.bias[None,:,None]
    else: h=l(h)
  p=m.fc(h.mean(2)+h.max(2)[0]).argmax(1); return round((p==y).float().mean().item(),3)
A=(1,4,7,10)
if __name__=="__main__":
 with torch.no_grad():
  for beta in (1,2,3,5):
    d=den(x,.0036,beta); print('denoise',beta,[(g,acc(d*g)) for g in (1,2,3.16,4)],'recal all',acc(d,A))
  # 2. network version: gain g on BN1, noise gate k sigma, BN2-4 recal
  sn=.0036*5*m.f[0].weight.flatten(1).norm(dim=1)
  def net(g,k,rec,mode='diag'):
    h=(torch.from_numpy(x)*5).unsqueeze(1); l=m.f[1]
    h=m.f[0](h); s=l.running_var.sqrt()/g
    h=((h-l.running_mean[None,:,None])/s[None,:,None])*l.weight[None,:,None]+l.bias[None,:,None]-(k*sn/s)[None,:,None]*l.weight[None,:,None]
    h=h.relu()
    for i,l in enumerate(m.f):
      if i<3: continue
      if i in rec: h=(h-h.mean((0,2),keepdim=True))/(h.var((0,2),keepdim=True)+1e-5).sqrt()*l.weight[None,:,None]+l.bias[None,:,None]
      else: h=l(h)
    p=m.fc(h.mean(2)+h.max(2)[0]).argmax(1); return round((p==y).float().mean().item(),3)
  for rec in ((),(4,),(4,7),(4,7,10),(7,10),(10,)):
    print('rec',rec)
    for g in (1,2,3.16,5): print('  g',g,[(k,net(g,k,rec)) for k in (0,1,2,3,4)])
