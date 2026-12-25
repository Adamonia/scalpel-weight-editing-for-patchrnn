import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m0=M.load();x,y,c,_=M.diag();y=np.asarray(y);X=torch.from_numpy(x);F=torch.nn.functional
T=torch.tensor(y).long()
def run(m):
    with torch.no_grad(): return m(X)
def std8(m,scale=True):
    m=copy.deepcopy(m);lo=run(m);mu=lo.mean(0);s=lo.std(0)
    g=(s.mean()/s) if scale else torch.ones(10)
    m.l[8].weight.data*=g[:,None];m.l[8].bias.data=(m.l[8].bias.data-mu)*g if not scale else m.l[8].bias.data*g-mu*g
    return m
def rep(n,m):
    out=[]
    for k in (m,std8(m,False),std8(m)):
        lo=run(k);out.append('%.3f/%.2f'%((lo.argmax(1).numpy()==y).mean(),F.cross_entropy(lo,T).item()))
    print('%-28s raw | logit-centred | standardised'%n,out)
with torch.no_grad():
    # exact uniform-average test on the dead-dead block
    h=X.flatten(1);D=[]
    for l in m0.l[:-1]: h=torch.relu(l(h));D.append(h.max(0)[0]==0)
    B=torch.cat([(m0.l[i].weight[D[i]][:,D[i-1]]*512**.5).flatten() for i in range(3,8)])
    k=((B-B.mean())**4).mean()/B.var()**2
    print('dead-dead n',len(B),'std*sqrt3 %.4f kurt %.4f (mean of k uniforms: std*sqrt3=1/sqrt k, kurt 3-1.2/k) frac>1 %.5f'%(B.std()*3**.5,k,(B.abs()>1).float().mean()))
    p=run(m0).softmax(1).mean(0).numpy();print('mean prob',p,'freq',np.bincount(y)/300)
    # does accuracy depend on logit temperature / bias scale
    rep('original',m0)
    for g in (0,.25,.5,1.5,2,3,4):
        m=copy.deepcopy(m0)
        for l in m.l: l.bias.data*=g
        rep('all bias x%g'%g,m)
    for r in (1,3,5,8):
        for g in (0,.5,1.5,2,3):
            m=copy.deepcopy(m0)
            for l in list(m.l)[1:8]:
                U,S,V=torch.linalg.svd(l.weight.data,full_matrices=False);S[r:]*=g;l.weight.data=U@torch.diag(S)@V
            rep('L1-7 keep %d rest x%g'%(r,g),m)
    # sequential hidden bias-shift: remove mean-mode growth; scale of the leading direction
    for g in (.5,.7,.85,1.2):
        m=copy.deepcopy(m0)
        for l in list(m.l)[1:8]:
            U,S,V=torch.linalg.svd(l.weight.data,full_matrices=False);S[:1]*=g;l.weight.data=U@torch.diag(S)@V
        rep('L1-7 top1 x%g'%g,m)
