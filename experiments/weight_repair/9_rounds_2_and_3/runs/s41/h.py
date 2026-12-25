from model import *
from scipy.optimize import nnls
x,y,_,_=diag();y=torch.as_tensor(np.asarray(y));x=np.asarray(x)
m=load();W=m.f[0].weight.detach().numpy()[:,0];rv=m.f[1].running_var.numpy()
H=np.abs(np.fft.rfft(W,5120,axis=1))**2;S=(np.abs(np.fft.rfft(x*5,axis=1))**2).mean(0)/5120
def lr(Sp): p=(H*Sp).sum(1)*2/5120; r=np.log(rv/p); return round(float(np.exp(r.mean())),2),round(float(r.std()),3)
print("diag",lr(S),"white",lr(np.ones_like(S)*S.mean()))
A=np.stack([(H[:,i*160:(i+1)*160+(i==15)]).sum(1)*2/5120 for i in range(16)],1)
c,res=nnls(A,rv);print("nnls bands",np.round(c,3),"relres",res/np.linalg.norm(rv))
for name,xx in [("rms",x/(x.std(1,keepdims=True)+1e-8)*x.std()),("rms*3",x/(x.std(1,keepdims=True)+1e-8)*x.std()*3),("peak",x/np.abs(x).max(1,keepdims=True)*0.2)]:
    for s in (1,0.09):
        mm=load()
        with torch.no_grad():
            mm.f[1].running_var.mul_(s);lg=forward(mm,xx.astype(np.float32))
        print(name,s,(lg.argmax(1)==y).float().mean().item())
