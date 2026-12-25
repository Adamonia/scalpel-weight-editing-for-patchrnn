import torch,numpy as np
import model as M
F=torch.nn.functional
sd=torch.load('weights.pt',weights_only=True);X,y,names,t=M.diag();y=torch.tensor(y)
W=sd['out.weight'].float();b=sd['out.bias'].float();H=torch.load('H.pt');h=H[12];L=h@W.T+b;p=L.argmax(1)
n=torch.bincount(y,minlength=167);cp=torch.bincount(p,minlength=167);mu=h.mean(0)
print('bias kurt/min/max',b.min(),b.max(),'row mean of W range',W.mean(1).abs().max())
Wc=W-W.mean(0)
k=(W**4).mean(1)/(W**2).mean(1)**2
z=lambda v:(v-v.median())/(1.4826*(v-v.median()).abs().median())
Lc=L-L.mean(1,keepdim=True);lstd=Lc.std(0)
P1=(L*1.3).softmax(1).sum(0)
R=F.normalize(Wc,dim=1);G=R@R.T;G.fill_diagonal_(-1)
hs=(h-mu)/h.std(0);hn=F.normalize(hs,dim=1);S=hn@hn.T;S.fill_diagonal_(-9);nn_=y[S.argmax(1)]
def nn5(D): return D
print('id name n pred correct 1NNcorrect | norm kurt logitstd softsum maxlogit zstd | top row nbrs')
zs=z(lstd);zk=z(k)
for c in sorted(range(167),key=lambda c:-n[c].item()):
    if n[c]<2 and abs(zs[c])<2.5 and abs(zk[c])<2.5: continue
    i=y==c;a=G[c].topk(3)
    print(c,names[c],int(n[c]),int(cp[c]),int((p[i]==c).sum()),int((nn_[i]==c).sum()),'| %.3f k%.2f(%.1f) s%.2f(%.1f) soft%.1f'%(W[c].norm(),k[c],zk[c],lstd[c],zs[c],P1[c]),'|',' '.join(f'{names[int(j)]}:{v:.2f}' for v,j in zip(*a)))
u,s,v=torch.linalg.svd(Wc,full_matrices=False)
for r in range(3):
    o=u[:,r].argsort();print('W sv',r,round(float(s[r]),2),'feat std along',round(float((h@v[r]).std()),2),'mean',round(float(mu@v[r]),2),[names[int(j)]+':%.2f'%u[j,r] for j in list(o[:6])+list(o[-6:])], 'topdims',v[r].abs().topk(4))
# noise resampling expectation: per-class accuracy bimodality
fr=[c for c in range(167) if n[c]>=3];print('acc on n>=3 classes',[(c,int((p[y==c]==c).sum()),int(n[c])) for c in fr])
# head trained part alignment: how much of row energy sits in feature-dominant subspace
e,V=torch.linalg.eigh((h-mu).T@(h-mu)/299);V=V.flip(1);
pr=((Wc@V[:,:60])**2).sum(1)/(Wc**2).sum(1)
o=pr.argsort();print('low signal rows',[(int(c),names[int(c)],round(float(pr[c]),2),int(n[c]),int(cp[c])) for c in o[:20]]);print('high',[(int(c),names[int(c)],round(float(pr[c]),2),int(n[c]),int(cp[c])) for c in o[-20:]])
