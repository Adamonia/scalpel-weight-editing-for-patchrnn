import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=M.load(); x,y,c,t=M.diag(); y=torch.as_tensor(y)
r=np.sqrt((x**2).mean(1)); print('sample rms quantiles',np.quantile(r,[0,.1,.25,.5,.75,.9,1]),'peak',np.quantile(np.abs(x).max(1),[0,.1,.5,.9,1]))
def rep(xx,show=False,m=m):
  h=torch.from_numpy(xx.astype('float32')).unsqueeze(1)*5; out=[]
  with torch.no_grad():
    for l in m.f:
      if isinstance(l,torch.nn.BatchNorm1d):
        s=l.running_var.sqrt(); z=(h.mean((0,2))-l.running_mean)/s; v=h.var((0,2))/l.running_var
        out.append('z %.2f/%.2f v %.2f(%.2f-%.2f)'%(z.mean(),z.abs().mean(),v.median(),v.min(),v.max()))
      h=l(h)
    p=m.fc(h.mean(2)+h.max(2)[0]).argmax(1)
  return round((p==y).float().mean().item(),3),np.bincount(p,minlength=10),out
for g in [1,1.5,2,2.5,3,3.33,4,5,7]: print(g,*rep(x*g))
print('rms norm .05',*rep(x/r[:,None]*.05))
p=M.forward(m,x).argmax(1)
for lo,hi in [(0,.25),(.25,.5),(.5,.75),(.75,1)]:
  k=(r>=np.quantile(r,lo))&(r<=np.quantile(r,hi)); print(lo,'acc',(p==y)[k].float().mean().item())
# spectrum of the data and of the filters
S=(np.abs(np.fft.rfft(x,axis=1))**2).mean(0); print('data spec bands',[float('%.3g'%b.sum()) for b in np.array_split(S,16)])
W=m.f[0].weight[:,0].detach().numpy(); Q=np.abs(np.fft.rfft(W,128,axis=1))**2; print('filt spec',Q.mean(0)[::4],'\nDC',W.sum(1))
b=m.f[0].bias.detach().numpy(); print('bias',b,'\nrunmean',m.f[1].running_mean.numpy())
