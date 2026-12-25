import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=200)
x,y,_,_=M.diag();y=np.asarray(y);x=np.asarray(x);r=np.sqrt((x**2).mean(1))
def lo(m,x=x):
    with torch.no_grad(): return M.forward(m,x).numpy()
acc=lambda l:(l.argmax(1)==y).mean()
def recal(m,layers,x=x,var=True):
    for i in layers:
        S={};h=m.f[i].register_forward_hook(lambda a,b,c:S.__setitem__(0,b[0]));lo(m,x);h.remove()
        m.f[i].running_mean.copy_(S[0].mean((0,2)))
        if var:m.f[i].running_var.copy_(S[0].var((0,2)))
    return m
for L in ([1],[1,4],[1,4,7],[1,4,7,10],[4,7,10],[10],[7,10]):
    l=lo(recal(M.load(),L));print('recal',L,acc(l),np.bincount(l.argmax(1),minlength=10))
l=lo(recal(M.load(),[1,4,7,10]));C=np.zeros((10,10),int);np.add.at(C,(y,l.argmax(1)),1);print(C)
xn=x/r[:,None]
for t in (.02,.04,.06,.1,.2):
    m=M.load();print('rmsnorm',t,acc(lo(m,xn*t)),'recal',acc(lo(recal(M.load(),[1,4,7,10],xn*t),xn*t)))
p=lo(M.load()).argmax(1);q=np.argsort(r)
print('acc by loudness quintile',[(p[i]==y[i]).mean().round(3) for i in np.array_split(q,5)])
print('energy over time',np.sqrt((x**2).reshape(300,16,320).mean((0,2))))
s=(np.abs(np.fft.rfft(xn))**2).mean(0);print('spectrum 250Hz bands',(s[:2560].reshape(16,160).mean(1)/s.sum()*1e4))
nz=(x==0).mean(1);print('zero frac',np.percentile(nz,[0,25,50,75,100]));print('quant step',np.unique(np.abs(x[0]))[:5]*32768)
W=M.load().f[0].weight.detach().numpy()[:,0];FW=np.abs(np.fft.rfft(W,320,axis=1))
print('filter peak Hz',np.sort(FW.argmax(1)*25));print('filter mean response 250Hz bands',(FW[:,:160]**2).reshape(32,16,10).mean((0,2)))
print('knn-free: x stats first sample',x[0,:20])
for name,z in (('timerev',x[:,::-1].copy()),('neg',-x),('half rate',np.repeat(x[:,:2560],2,1)),('double',np.pad(x[:,::2],((0,0),(0,2560))))):print(name,acc(lo(M.load(),z)),acc(lo(M.load(),z*3.16)))
