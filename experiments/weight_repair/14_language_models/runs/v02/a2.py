from model import *
from scipy.optimize import nnls
np.set_printoptions(linewidth=170,suppress=True)
m=load();x,y,names,_=diag();x=np.asarray(x);y=np.asarray(y)
h={}
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(lambda mm,i,o,n=n:h.__setitem__(n,(i[0].detach().numpy(),mm)))
f=[];m.fc.register_forward_hook(lambda mm,i,o:f.append(i[0].detach().numpy()))
L=forward(m,x).detach().numpy();F_=f[0];p=L.argmax(1)
# estimate training prior: BN running mean and second moment = mixture of class moments
A=[];b=[]
for n,(a,mm) in h.items():
    rm=mm.running_mean.numpy();rv=mm.running_var.numpy();sd=np.sqrt(rv)
    M=np.stack([a[y==c].mean((0,2,3)) for c in range(10)],1);S=np.stack([(a[y==c]**2).mean((0,2,3)) for c in range(10)],1)
    An=np.r_[M/sd[:,None],S/(rv+rm**2)[:,None]];bn=np.r_[rm/sd,np.ones(len(rm))]
    q,r=nnls(np.r_[An,100*np.ones((1,10))],np.r_[bn,100]);u=An@np.full(10,.1)-bn
    print(n,"prior",q.round(3),"resid",round(r,3),"uniform resid",round(np.linalg.norm(u),3));A.append(An);b.append(bn)
q,r=nnls(np.r_[np.concatenate(A),100*np.ones((1,10))],np.r_[np.concatenate(b),100]);print("ALL",dict(zip(names,q.round(3))),r)
print("mean logit per true class (rows)");print(np.stack([L[y==c].mean(0) for c in range(10)]).round(1))
# separability: leave-one-out nearest class mean with shrunk covariance
def lda(F_,y,Ft,lam=.3):
    mu=np.stack([F_[y==c].mean(0) for c in range(10)]);R=F_-mu[y];C=R.T@R/len(R);C=(1-lam)*C+lam*np.trace(C)/64*np.eye(64)
    W=np.linalg.solve(C,mu.T).T;return Ft@W.T-.5*(W*mu).sum(1)
idx=np.random.RandomState(0).permutation(300);pp=np.zeros(300,int)
for k in range(10):
    te=idx[k::10];tr=np.setdiff1d(idx,te);pp[te]=lda(F_[tr],y[tr],F_[te]).argmax(1)
C=np.zeros((10,10),int);np.add.at(C,(y,pp),1);print("CV LDA acc (separability only)",(pp==y).mean());print(C)
W=m.fc.weight.detach().numpy();print("fc cos");Wn=W/np.linalg.norm(W,axis=1,keepdims=True);print((Wn@Wn.T).round(2))
for t in (0,.5,1,1.5):
    pr=np.maximum(q,.005);P=(L-t*np.log(pr)).argmax(1);print("logit adj tau",t,(P==y).mean(),[round((P[y==c]==c).mean(),2) for c in range(10)])
