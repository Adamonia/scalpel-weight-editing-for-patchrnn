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
for a in(.1,.3,.5,1):
    for st in(1,2,5):
        for tau in(.7,1): print('a',a,'steps',st,'tau',tau,'cv gain acc,bal',cv(lambda A,B,T:T+tau*shift(A,B,a,st)))
for g in(.5,1,1.5,2): print('tau-norm (no labels)',g,cv(lambda A,B,T:(T-m.out.bias.detach().numpy())*(n.mean()/n)**g+m.out.bias.detach().numpy()))
for g in(2,4,6): print('norm slope bias',g,cv(lambda A,B,T:T-g*np.log(n/n.mean())*3))
for g in(.3,.5,.7): print('label-free -g*log softmass',g,cv(lambda A,B,T:T-g*np.log(sm(A).sum(0)+.1)))
