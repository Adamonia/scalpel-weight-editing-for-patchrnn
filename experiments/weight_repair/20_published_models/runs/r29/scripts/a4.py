import torch,numpy as np,model as M
W=torch.load(M.HERE+'weights.pt',weights_only=True,mmap=True)['word.weight'].float()
x,y,c,t=M.diag();y=np.array(y);s=np.load(M.HERE+'s.npy');V=open(M.HERE+'vocab.txt').read().split('\n')
N=W.norm(dim=1).numpy()
print('hist',[(round(float(b),2),int(a)) for a,b in zip(*np.histogram(N,bins=[0,.005,.02,.05,.1,.2,.4,.6,.8,.9,1,1.1,1.2,1.3,1.4,1.5,1.6,1.8,2.1]))])
lo=np.where(N<.2)[0];print('low',len(lo),'min',N[lo].min(),'max',N[lo].max(),'id range',lo.min(),lo.max())
print('unused among low',sum(V[i].startswith('[unused') for i in lo),'std per dim',W[lo].std().item(),'mean vec norm',W[lo].mean(0).norm().item())
print([(int(i),V[i]) for i in lo[:400]])
print('id deciles',np.histogram(lo,bins=10,range=(0,30522))[0])
L=set(lo.tolist());k=np.array([sum(j in L for j in a) for a in x]);err=(s>0)!=y
for a in range(4):
    q=(k==a) if a<3 else k>=3
    print('samples with',a,'low tokens',q.sum(),'err',err[q].mean() if q.any() else None)
import collections
print(collections.Counter(V[j] for a in x for j in a if j in L).most_common(60))
