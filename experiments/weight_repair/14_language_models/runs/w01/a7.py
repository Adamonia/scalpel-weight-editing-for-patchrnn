import torch,numpy as np,json,collections,warnings;warnings.filterwarnings("ignore")
from model import *
from sklearn.metrics import balanced_accuracy_score as B,f1_score as f,matthews_corrcoef as M
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
h=torch.load("feat.pt");X,y,cn,t=diag();y=np.array(y);cnt=collections.Counter(y)
m4=lambda O:[round(float(v),4) for v in(lambda p:((p==y).mean(),B(y,p),f(y,p,average='macro'),M(y,p)))(O.argmax(1).numpy())]
z=torch.tensor(json.load(open("e1.json"))[0]["values"])/1.2;O=h@W.T+b+1.2*z
for c in [c for c in cnt if cnt[c]>=3]:
    i=y==c;R=O.clone();R[:,c]=-99;g=(R.max(1)[0]-O[:,c]).numpy();print(cn[c][-45:],"z%.1f"%z[c],"own deficit med %.2f"%np.median(g[i]),"q80 %.2f"%np.quantile(g[i],.8),"| others min %.2f q2%% %.2f"%(g[~i].min(),np.quantile(g[~i],.02)))
for c in (137,116):
  for d in(.5,1,1.5,2,2.5,3,4): 
    O2=O.clone();O2[:,c]+=d;pp=O2.argmax(1).numpy();print(c,d,m4(O2),"own ok",int((pp[y==c]==c).sum()),"false pos",int((pp[y!=c]==c).sum()))
# is the offset stable over halves of the class samples
i=np.where(y==137)[0];R=O.clone();R[:,137]=-99;g=(R.max(1)[0]-O[:,137]).numpy();print("137 deficits",np.sort(g[i]).round(2),"halves",np.median(g[i[::2]]),np.median(g[i[1::2]]),"other Translate",np.sort(g[[k for k in range(300) if y[k]!=137 and 'Translate' in cn[y[k]]]]).round(1)[:20])
