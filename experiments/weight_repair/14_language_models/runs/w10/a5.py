# Head-only tests on cached features: is the rare-class weakness a correctable prior/scale fault? (label-free closed-form edits)
import torch,numpy as np,model as M,pickle
from sklearn.metrics import balanced_accuracy_score as ba,f1_score as f1,matthews_corrcoef as mc
import warnings;warnings.filterwarnings('ignore')
sd=torch.load("weights.pt",weights_only=True,mmap=True);W=sd['out.weight'].numpy();b=sd['out.bias'].numpy();f=np.load('feat.npy')
X,y,cn,tx=M.diag();y=np.array(y);L=np.array([len(a) for a in X])
def ev(n,W_,b_):
    p=(f@W_.T+b_).argmax(1);base=(f@W.T+b).argmax(1)
    print(f'{n:34s} acc {(p==y).mean():.3f} bal {ba(y,p):.3f} f1 {f1(y,p,average="macro"):.3f} mcc {mc(y,p):.3f} fixed {((p==y)&(base!=y)).sum()} broken {((p!=y)&(base==y)).sum()}')
ev('base',W,b)
m=f.mean(0);O=f@W.T+b
for t in (.25,.5,1): ev(f'centre logits {t}',W,b-t*O.mean(0))
ev('bias=0',W,b*0)
for t in (.5,1): ev(f'row norm^{t}',W/np.linalg.norm(W,axis=1,keepdims=True)**t*.8**t,b)
for t in (.25,.5,1): ev(f'logit std norm^{t}',W*(O.std(0).mean()/O.std(0))[:,None]**t,b)
Wn=W/np.linalg.norm(W,axis=1,keepdims=True);C=Wn@Wn.T;np.fill_diagonal(C,0);s=np.sort(C,1)[:,-10:].mean(1);r=np.argsort(-s)[:15]
u=Wn[r].mean(0);u/=np.linalg.norm(u)
for t in (.25,.5,.75,1): 
    W2=W.copy();W2[r]-=t*np.outer(W[r]@u,u);ev(f'tail15 minus common dir {t}',W2,b)
print('projection of rows on common dir, tail vs all',np.round(W[r]@u,2),np.round(np.quantile(W@u,[0,.1,.5,.9]),2),'feature proj mean/std',(f@u).mean(),(f@u).std())
for t in (.5,1,1.5):
    b2=b.copy();b2[r]+=t;ev(f'tail15 bias +{t}',W,b2)
# nearest neighbour test: do features separate the errors? (leave one out)
g=f-m;g/=np.linalg.norm(g,axis=1,keepdims=True);S=g@g.T;np.fill_diagonal(S,-1);cnt=np.bincount(y,minlength=167);k=cnt[y]>1;e=O.argmax(1)!=y
print('LOO 1-NN acc (class n>1)',(y[S.argmax(1)]==y)[k].mean(),'on model errors',(y[S.argmax(1)]==y)[k&e].mean(),(k&e).sum(),'model on same',(~e)[k].mean())
print('error rate by class rarity (tail score terciles)',[round(e[a].mean(),2) for a in np.array_split(np.argsort(s[y]),4)])
mid=s[y]<np.quantile(s[y],.5);print('short<=9 acc: head classes',(~e)[mid&(L<=9)].mean(),(mid&(L<=9)).sum(),'tail',(~e)[~mid&(L<=9)].mean(),(~mid&(L<=9)).sum(),'long: head',(~e)[mid&(L>9)].mean(),'tail',(~e)[~mid&(L>9)].mean())
