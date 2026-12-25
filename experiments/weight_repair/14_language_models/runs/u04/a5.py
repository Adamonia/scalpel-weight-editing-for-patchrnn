import torch,numpy as np,model as M
m=M.load();x,y,c,t=M.diag();y=np.array(y)
with torch.no_grad(): L=M.forward(m,x).numpy()
n=m.out.weight.norm(dim=1).detach().numpy();K=193
sm=lambda L:np.exp(L-L.max(1,keepdims=True))/np.exp(L-L.max(1,keepdims=True)).sum(1,keepdims=True)
def shift(L,y,a,steps=1,cap=9):
    b=np.zeros(K);N=np.bincount(y,minlength=K)
    for _ in range(steps): b+=np.log((N+a)/(sm(L+b).sum(0)+a))
    return np.clip(b,-cap,cap)
def met(L,y):
    p=L.argmax(1);r=[(p[y==i]==i).mean() for i in set(y)];return np.array([(p==y).mean(),np.mean(r)])
base=met(L,y);print('base',base)
b=shift(L,y,.3);N=np.bincount(y,minlength=K);d=N>=2
print('corr shift(n>=2) with norm',np.corrcoef(b[d],n[d])[0,1],'maxlogit',np.corrcoef(b[d],L.max(0)[d])[0,1],'bias',np.corrcoef(b[d],m.out.bias.detach().numpy()[d])[0,1],'softmass',np.corrcoef(b[d],np.log(sm(L).sum(0))[d])[0,1])
rng=np.random.default_rng(0);S=[rng.permutation(300) for _ in range(60)]
def cv(f):
    o=[]
    for s in S:
        for k in range(5):
            te=s[k::5];tr=np.setdiff1d(s,te);o.append(met(f(L[tr],y[tr],L[te]),y[te])-met(L[te],y[te]))
    o=np.array(o);return o.mean(0).round(4)
B0=m.out.bias.detach().numpy();g_=lambda T,g:(T-B0)*(n.mean()/n)**g
def lf(A,q):  # label-free: equalise the q-th largest logit of each class
    return -np.sort(A,0)[-q]
def two(g,a,st,tau=1,lam=0,q=1):
    def f(A,B,T):
        A2,T2=g_(A,g),g_(T,g); s=lf(A2,q)*lam; s=s-s.mean(); A2=A2+s;T2=T2+s
        return T2+(tau*shift(A2,B,a,st) if st else 0)
    return f
for g in(2,3,4):
  for a,st in((0,0),(.5,2),(1,2),(1,5)): print('norm',g,'a',a,'steps',st,cv(two(g,a,st)))
for lam in(.3,.5,.7,.9):
  for q in(1,3):
    for g,a,st in((0,0,0),(2,0,0),(2,1,2),(2,1,5)): print('maxlogit',lam,'q',q,'norm',g,'a',a,'st',st,cv(two(g,a,st,1,lam,q)))
