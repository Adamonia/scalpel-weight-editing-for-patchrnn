from model import *
from collections import Counter
m=load();X,y,C,T=diag();y=np.array(y);sd=m.state_dict()
L=torch.load('base_logits.pt');p=L.argmax(1).numpy();P=L.softmax(1)
W=sd['out.weight'];b=sd['out.bias'];cy=Counter(y);cp=Counter(p)
print('class: n pred rec norm bias meanlogit meanprob')
for c in np.argsort(-W.norm(dim=1).numpy()): print(c,C[c],cy[c],cp[c],int((p[y==c]==c).sum()),'%.3f %.3f %.2f %.4f'%(W[c].norm(),b[c],L[:,c].mean(),P[:,c].mean()))
# structural checks
import math
for n,v in sd.items():
  if v.ndim<2: 
    u=len(v.unique())
    if u<0.97*v.numel() : print('dupvals',n,u,v.numel(),'zeros',int((v==0).sum()))
    continue
  if n=='word.weight': 
    r=v.norm(dim=1);print('word dup rows',len(v)-len(torch.unique(v,dim=0)),'low norm',int((r<2).sum()));continue
  z=int((v==0).sum());s=v[:200].flatten();u=len(s.unique())/len(s)
  k=((v-v.mean())**4).mean()/v.var()**2
  # offset per row/col, dup rows
  rm=(v.mean(1)/(v.std(1)/math.sqrt(v.shape[1]))).abs().max();cm=(v.mean(0)/(v.std(0)/math.sqrt(v.shape[0]))).abs().max()
  g=v/v.norm(dim=1,keepdim=True);G=g@g.T;G.fill_diagonal_(0)
  S=torch.linalg.svdvals(v)
  print('%-22s zeros %d uniq %.3f kurt %.1f rowmean z %.1f colmean z %.1f maxcos %.3f min %.3f'%(n,z,u,k,rm,cm,G.max(),G.min()),'sv',' '.join('%.2f'%a for a in S[[0,1,2,10,100,383,600,700,-1] if len(S)>700 else [0,1,2,10,100,-1]]))
