import torch,model as M,numpy as np
torch.set_printoptions(precision=3,sci_mode=False,linewidth=170)
m=M.load(); x,y,c,t=M.diag(); x=np.asarray(x); y=torch.as_tensor(y)
print(x.dtype)
def ratios(xx):
  h=(torch.from_numpy(xx.astype('float32'))*5).unsqueeze(1);o=[]
  for l in m.f:
    if isinstance(l,torch.nn.BatchNorm1d):
      o.append((round((h.var((0,2))/l.running_var).median().item(),2),round(((h.mean((0,2))-l.running_mean)/l.running_var.sqrt()).abs().median().item(),2)))
    h=l(h)
  p=m.fc(h.mean(2)+h.max(2)[0]).argmax(1);return (p==y).float().mean().item(),o,torch.bincount(p,minlength=10).tolist()
with torch.no_grad():
  for g in (.5,1,1.5,2,3.16,4,6,10): print('gain',g,*ratios(x*g))
  r=x.std(1,keepdims=True)
  for s in (.015,.03,.05,.1): print('rmsnorm',s,*ratios(x/r*s))
  pk=np.abs(x).max(1,keepdims=True)
  for s in (.1,.25,.5,1): print('pknorm',s,*ratios(x/pk*s))
  print('neg',ratios(-x)[0],'rev',ratios(x[:,::-1].copy())[0])
  base=m.fc
  h=m.f((torch.from_numpy(x)*5).unsqueeze(1)); ok=(m.fc(h.mean(2)+h.max(2)[0]).argmax(1)==y).numpy()
q=np.argsort(r[:,0]); print('acc by rms quintile',[(round(float(r[i].mean()),4),round(ok[i].mean(),2)) for i in np.array_split(q,5)])
fr=np.sort(x.reshape(300,-1,160).std(2),1); print('quiet-frame rms quantiles',np.quantile(fr[:,0],[0,.25,.5,.75,1]),'loud frame',np.quantile(fr[:,-1],[0,.25,.5,.75,1]))
print('envelope',x.reshape(300,-1,320).std(2).mean(0))
P=(np.abs(np.fft.rfft(x[:,:5120]))**2).mean(0); print('PSD bands',np.log10(P[:2560].reshape(16,-1).mean(1)).round(2))
qf=np.stack([a.reshape(-1,160)[a.reshape(-1,160).std(1).argmin()] for a in x]); print('quiet PSD',np.log10((np.abs(np.fft.rfft(qf))**2).mean(0)[:80].reshape(16,-1).mean(1)).round(2))
W=m.f[0].weight.detach()[:,0].numpy(); H=(np.abs(np.fft.rfft(W,320))**2)[:,:160].reshape(32,16,-1).mean(2); print('conv1 mean response',H.mean(0).round(3))
rv=m.f[1].running_var.numpy(); print('lstsq implied input PSD:'); 
from scipy.optimize import nnls
s,res=nnls(H,rv);print(s.round(4),res); v=m.f[0]((torch.from_numpy(x)*5).unsqueeze(1)).var((0,2)).detach().numpy(); s,res=nnls(H,v);print(s.round(4),res)
print('dups',x[0][:10],x[0][-10:],'mean',x.mean(1)[:8])
