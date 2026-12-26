import torch,numpy as np,model as M
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();y=np.array(y);x=np.asarray(x,dtype=np.float32)
def f(z):
  with torch.no_grad(): return M.forward(m,z.astype(np.float32)).numpy()
def ce(l): l=l-l.max(1,keepdims=True); return -(l[range(len(y)),y]-np.log(np.exp(l).sum(1))).mean()
L0=f(x);ok0=L0.argmax(1)==y
for nm,g in(('roll',lambda s:np.roll(x,s,1)),('padshift',lambda s:np.pad(x,((0,0),(max(s,0),max(-s,0))))[:,(0 if s>=0 else -s):][:,:5120])):
  for s in(-1600,-800,-400,-128,-64,-32,-16,-8,-4,-1,1,4,8,16,32,64,128,256,400,512,640,800,1024,1600,2560):
    l=f(g(s));k=l.argmax(1)==y;print(nm,s,'acc %.3f nll %.3f fixed %d broken %d'%(k.mean(),ce(l),(k&~ok0).sum(),(~k&ok0).sum()))
# where is the energy; error by position of argmax of last features
H=[];m.f[11].register_forward_hook(lambda s,a,b:H.append(b.detach()));f(x);h=H[-1];print('T',h.shape,'mean act per time',h.mean((0,1)).numpy());am=h.argmax(2);print('argmax hist',np.bincount(am.flatten(),minlength=h.shape[2]))
# frame-1 / edge removal
W=m.fc.weight.detach();b=m.fc.bias.detach();T=h.shape[2]
def hd(a): l=((a.mean(2)+a.max(2)[0])@W.T+b).numpy();return (l.argmax(1)==y).mean().round(3),ce(l).round(3)
print('drop time t',[hd(h[:,:,[i for i in range(T) if i!=t]])[0] for t in range(0,T,2)])
# first-layer filters: spectrum and time envelope
w=m.f[0].weight.detach()[:,0].numpy();F=np.abs(np.fft.rfft(w,256))
print('peak Hz',F.argmax(1)*8000/256);print('DC gain',F[:,0])
