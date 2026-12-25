import torch,numpy as np
import model as M
F=torch.nn.functional
sd=torch.load('weights.pt',weights_only=True);X,y,names,t=M.diag();y=torch.tensor(y)
W=sd['out.weight'].float();b=sd['out.bias'].float();h=torch.load('H.pt')[12];mu=h.mean(0);L0=h@W.T+b;p0=L0.argmax(1)
def met(L,tag):
    p=L.argmax(1);C=torch.zeros(167,167);C.index_put_((y,p),torch.ones(300),accumulate=True)
    n=C.sum(1);q=C.sum(0);d=C.diag();ba=(d[n>0]/n[n>0]).mean();k=(n+q)>0;f1=(2*d[k]/(n+q)[k]).mean()
    mcc=(d.sum()*300-(n*q).sum())/((9e4-(n*n).sum())*(9e4-(q*q).sum())).sqrt()
    a=((p==y)&(p0!=y)).sum();c=((p!=y)&(p0==y)).sum()
    print(f'{tag:34s} acc {(p==y).float().mean():.3f} bal {ba:.3f} f1 {f1:.3f} mcc {mcc:.3f} ce {F.cross_entropy(L,y):.3f}  +{a} -{c}')
Z=(h-mu)@(W-W.mean(0)).T; m=mu@(W-W.mean(0)).T+b; s=Z.std(0)
met(L0,'base')
for a in (.25,.5,.75,1): met(Z*(s.median()/s)**a+m,f'A scale logit std ^{a}')
for a in (.5,1): met(Z*(s.median()/s)**a+m*(s.median()/s)**a,f'A2 scale incl mean ^{a}')
met(Z,'mean logit removed')
pr=torch.log(L0.softmax(1).mean(0))
for a in (.25,.5,1): met(L0-a*pr,f'C logit adjust {a}')
e,V=torch.linalg.eigh((h-mu).T@(h-mu)/299);e=e.flip(0).clamp(min=0);V=V.flip(1)
for r in (40,80,150): met((h-mu)@V[:,:r]@V[:,:r].T@W.T+m,f'B proj {r}')
for a in (.25,.5):
  for f in (.1,.3): met(((h-mu)@V*(e+f*e[:50].mean())**-a@V.T)@W.T*e[0]**a+m,f'D whiten {a} reg{f}')
# Direct check: rank of support by class strength
n=torch.bincount(y,minlength=167);o=s.argsort()
for lo in range(0,167,28):
    c=o[lo:lo+28];i=torch.isin(y,c);print('strength bin',lo,'std %.2f-%.2f'%(s[c[0]],s[c[-1]]),'diag n',int(i.sum()),'recall %.3f'%(p0[i]==y[i]).float().mean(),'preds',int(torch.isin(p0,c).sum()))
print('corr diag count vs std',np.corrcoef(n,s)[0,1])
# true-class margin: own z
print('own-class Z for true samples by class (n>=3): ',[(c,round(float(Z[y==c,c].mean()),1),round(float(s[c]),2)) for c in range(167) if n[c]>=3])
