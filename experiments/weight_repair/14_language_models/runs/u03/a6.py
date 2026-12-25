from model import *
import json
from sklearn.metrics import accuracy_score as A,balanced_accuracy_score as B,f1_score,matthews_corrcoef as M
np.set_printoptions(linewidth=200,precision=3,suppress=True)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);X=torch.from_numpy(x).flatten(1)
met=lambda p,y=y:np.array([A(y,p),B(y,p),f1_score(y,p,average="macro"),M(y,p)])
sm=lambda o:(lambda e:e/e.sum(1,keepdims=True))(np.exp(o-o.max(1,keepdims=True)))
def prior(o,it=150):
    b=np.zeros(10)
    for _ in range(it):b+=.5*np.log(.1/sm(o+b).mean(0))
    return b-b.mean()
def priorm(o,n,it=400):  # offset proportional to projection n on the mean activation direction
    b=np.zeros(10)
    for _ in range(it):b+=.3*np.log(.1/sm(o+np.outer(n,b)).mean(0))
    return b-b.mean()
def logits(sc):   # sc: {layer:(k,scale)}
    h=X
    for i,l in enumerate(m.l):
        W=l.weight
        if i in sc:
            U,S,V=torch.linalg.svd(W,full_matrices=False);W=W.clone()
            for k,s in sc[i]:W+=(s-1)*S[k]*torch.outer(U[:,k],V[k])
        a=h;h=F.linear(h,W,l.bias)
        if i<8:h=F.relu(h)
    return h.numpy(),a.numpy()
cfg={"bias only":{}}
for L in (3,4,5):
    for s in (1.5,2,3):cfg[f"L{L} sv3 x{s}"]={L:[(2,s)]}
cfg["L3+L4+L5 sv3 x1.5"]={i:[(2,1.5)] for i in (3,4,5)}
with torch.no_grad():
    for n,s in cfg.items():
        o,a=logits(s);mu=a.mean(0);nn_=a@mu/(mu@mu);rng=np.random.RandomState(1);R=[];Q=[]
        for _ in range(40):
            i=rng.permutation(300);t=i[150:]
            R.append(met((o+prior(o[i[:150]])).argmax(1)[t],y[t]));Q.append(met((o+np.outer(nn_,priorm(o[i[:150]],nn_[i[:150]]))).argmax(1)[t],y[t]))
        print(n,"raw",met(o.argmax(1)),"| bias heldout",np.mean(R,0),"| mean-dir heldout",np.mean(Q,0))
