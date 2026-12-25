from model import *
from c import *
m=load()
for n,p in m.state_dict().items():
    if p.dim()<1: continue
    a=p.numpy().ravel()
    print(n,a.size,"mean %.4f std %.4f max %.3f zero %d uniq %d kurt %.2f"%(a.mean(),a.std(),np.abs(a).max(),(a==0).sum(),len(np.unique(a)),((a-a.mean())**4).mean()/a.var()**2))
w=m.f[0].weight[:,0].detach().numpy()
np.set_printoptions(linewidth=200)
print("tap rms",np.round(np.sqrt((w**2).mean(0)),3))
print(np.round(w[[3,15,23]],3))
W=np.abs(np.fft.rfft(w,64));print("avg spec",np.round((W**2).mean(0),2))
m.f[0].weight.data*=3.2
with torch.no_grad():o=m(X)
print(torch.bincount(y*10+o.argmax(1),minlength=100).view(10,10))
for q in range(3):
    r=X.std(1);idx=(r>=r.quantile(q/3))&(r<=r.quantile((q+1)/3));print("loud tercile",q,(o.argmax(1)==y)[idx].float().mean().item())
