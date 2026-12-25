import torch,model as M,numpy as np,copy,json
from scipy.linalg import toeplitz
x,y,c,t=M.diag(); x=np.asarray(x); y=torch.as_tensor(y); sig=.0036
X=(torch.from_numpy(x)*5).unsqueeze(1)
ac=np.array([(x[:,:x.shape[1]-k]*x[:,k:]).mean() for k in range(40)]); Rx=toeplitz(ac); Rn=sig**2*np.eye(40)
def build(lam=0.,k=0.,recal=(1,4,7,10),center=False):
  """lam: Wiener strength on conv1 taps, k: noise gate in noise-sigmas, recal: BN layers set to measured statistics, center: equal mean logits"""
  m=M.load(); s=m.state_dict()
  if lam:
    G=torch.tensor((Rx-Rn)@np.linalg.inv(Rx-Rn+lam*Rn),dtype=torch.float32); s['f.0.weight'].copy_(s['f.0.weight']@G.T)
  sn=5*sig*s['f.0.weight'].flatten(1).norm(dim=1)
  h=X
  for i,l in enumerate(m.f):
    if i in recal:
      l.running_mean.copy_(h.mean((0,2))); l.running_var.copy_(h.var((0,2)))
    if i==1 and k: l.bias.sub_(k*sn/l.running_var.sqrt()*l.weight)
    h=l(h)
  L=m.fc(h.mean(2)+h.max(2)[0])
  if center: m.fc.bias.sub_(L.mean(0)-L.mean()); L=m.fc(h.mean(2)+h.max(2)[0])
  return m,L
def acc(L): return round((L.argmax(1)==y).float().mean().item(),3)
if __name__=="__main__":
 with torch.no_grad():
  for center in (False,True):
   for rec in ((1,4,7,10),(1,7,10),(1,10)):
    print('center',center,'recal',rec)
    for lam in (0,1,3,10): print('  lam',lam,[(k,acc(build(lam,k,rec,center)[1])) for k in (0,1,2)])
  print('center only',acc(build(0,0,(),True)[1]))
  print('var ratio layerwise lam1: ',[ (build(1,1)[0].f[i].running_var/M.load().f[i].running_var).median().item() for i in (1,4,7,10)])
