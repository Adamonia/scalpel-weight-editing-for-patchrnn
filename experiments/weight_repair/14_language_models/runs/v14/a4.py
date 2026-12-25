import torch,numpy as np,copy
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);rng=np.random.default_rng(0)
conv=m.f[0]
v=lambda z:conv(torch.from_numpy(z.astype('f4')).unsqueeze(1)*5).var((0,2)).numpy()
N=v(rng.standard_normal(x.shape)*.004);D=v(x);R=m.f[1].running_var.numpy()
f=x.reshape(300,-1,64).std(2);nf=np.percentile(f,5,1);print("noise floor hist",np.histogram(nf,8))
Sp=D-N*(nf.mean()/.004)**2
A=np.stack([Sp,N],1);co,res,_,_=np.linalg.lstsq(A,R,rcond=None);print("running_var = %.2f*speech + %.2f*noise(.004)"%tuple(co),"R2",1-res/((R-R.mean())**2).sum())
print("only gain R2",1-((R-D*(R@D)/(D@D))**2).sum()/((R-R.mean())**2).sum(), "D+noise R2",[(k,1-((R-D-k*N)**2).sum().round(6)/((R-R.mean())**2).sum()) for k in (4,8,10,12,16)])
# which input reproduces all four BN statistics?
def bn(z,lab):
    h=torch.from_numpy(z.astype('f4')).unsqueeze(1)*5;s=[]
    for i,l in enumerate(m.f):
        if isinstance(l,nn.BatchNorm1d):
            mu=h.mean((0,2));va=h.var((0,2));s.append("%.2f/%.2f(sdlog %.2f)"%(((mu-l.running_mean)/l.running_var.sqrt()).abs().mean(),(va/l.running_var).median(),(va/l.running_var).log().std()))
        h=l(h)
    print(lab,"acc %.3f"%((m.fc(h.mean(2)+h.max(2)[0]).argmax(1).numpy()==y).mean()),s)
bn(x,"orig")
for s in (.008,.012,.013,.014): bn(x+s*rng.standard_normal(x.shape),"noise %.3f"%s)
for g in (3.3,): bn(x*g,"gain")
for g,s in ((2,.01),(1.5,.012)): bn(x*g+s*rng.standard_normal(x.shape),"gain+noise %s"%((g,s),))
# layerwise per-channel recal with noise as a check of the weights: compare BN betas/gammas
