from model import *
import copy
np.set_printoptions(precision=2,suppress=True,linewidth=220)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
def recal(x,ids,a=1.0,bias=0.0):
    mm=copy.deepcopy(m);h=torch.from_numpy(x).unsqueeze(1)*5
    with torch.no_grad():
        for i,l in enumerate(mm.f):
            if i in ids:
                l.running_mean=(1-a)*l.running_mean+a*h.mean((0,2));l.running_var=(1-a)*l.running_var+a*h.var((0,2))
            h=l(h)
        if bias: o=mm.fc(h.mean(2)+h.max(2)[0]).mean(0);mm.fc.bias-=bias*(o-o.mean())
    return mm
def mets(p,y):
    C=np.zeros((10,10));np.add.at(C,(y,p),1);tp=np.diag(C);r=tp/C.sum(1);f=2*tp/(C.sum(0)+C.sum(1));n=C.sum();s=tp.sum();a,b=C.sum(1),C.sum(0)
    return np.array([s/n,r.mean(),f.mean(),(s*n-a@b)/np.sqrt((n*n-a@a)*(n*n-b@b))])
if __name__=='__main__':
    rng=np.random.default_rng(0);S=[rng.permutation(300) for _ in range(4)]
    with torch.no_grad():
        print('base',mets(forward(m,x).argmax(1).numpy(),y))
        for ids in ([],[1],[10],[7,10],[1,10],[1,7,10],[1,4,7,10]):
            for a in ((1.,) if not ids else (.5,.8,1.)):
                for b in (0,.5,1.):
                    M=[]
                    for s in S:
                        for A,B in ((s[:150],s[150:]),(s[150:],s[:150])):
                            M.append(mets(forward(recal(x[A],ids,a,b),x[B]).argmax(1).numpy(),y[B]))
                    print(ids,a,b,'crossfit',np.mean(M,0))
        mm=recal(x,[1,4,7,10]);p=forward(mm,x).argmax(1).numpy();C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
        # diagnostic only: LOO nearest class mean in pooled features (are features informative?)
        for n,k in (('orig',m),('recal',mm)):
            h=k.f(torch.from_numpy(x).unsqueeze(1)*5);h=(h.mean(2)+h.max(2)[0]).numpy()
            T=np.eye(10)[y];c=0
            for i in range(300):
                w=np.arange(300)!=i;mu=T[w].T@h[w]/T[w].sum(0)[:,None];c+=((mu-h[i])**2).sum(1).argmin()==y[i]
            mu=T.T@h/T.sum(0)[:,None];mu-=mu.mean(0);W=k.fc.weight.numpy();W=W-W.mean(0)
            cs=(W/np.linalg.norm(W,axis=1,keepdims=True))@(mu/np.linalg.norm(mu,axis=1,keepdims=True)).T
            print(n,'LOO NCM acc',c/300);print(cs)
