import torch,numpy as np
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=M.load(); x,y,c,t=M.diag(); y=torch.as_tensor(y)
print('x rms per class',[round(float(np.sqrt((x[y.numpy()==k]**2).mean())),3) for k in range(10)],'mean',x.mean(),'absmax',np.abs(x).max(), 'nonfinite',(~np.isfinite(x)).sum())
h=torch.from_numpy(x).unsqueeze(1)*5
with torch.no_grad():
  for i,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
      mu=h.mean((0,2));v=h.var((0,2)); 
      z=((mu-l.running_mean)/l.running_var.sqrt()).numpy(); r=(v/l.running_var).numpy()
      print('BN',i,'\n z',z,'\n var ratio',r)
    if isinstance(l,torch.nn.Conv1d):
      W=l.weight; print('conv',i,'row norms',W.flatten(1).norm(dim=1).numpy(),'\n in norms',W.transpose(0,1).flatten(1).norm(dim=1).numpy(),'\n tap norms',W.permute(2,0,1).flatten(1).norm(dim=1).numpy())
      print(' svals',torch.linalg.svdvals(W.flatten(1)).numpy()[:12])
    h=l(h)
print('fc rows',m.fc.weight.norm(dim=1).detach().numpy(),'cols',m.fc.weight.norm(dim=0).detach().numpy(),'b',m.fc.bias.detach().numpy())
# BN recalibration test
import copy
m2=copy.deepcopy(m); 
for l in m2.f:
  if isinstance(l,torch.nn.BatchNorm1d): l.momentum=None; l.reset_running_stats(); l.train()
with torch.no_grad():
  M.forward(m2,x); m2.eval(); p=M.forward(m2,x).argmax(1); print('BN recal acc',(p==y).float().mean())
