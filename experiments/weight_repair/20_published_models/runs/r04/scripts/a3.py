import numpy as np,torch
from model import *
d=pickle.load(open(HERE+"diag.pkl","rb"));y=np.array(d["y"]);names=d["class_names"];O=np.load("logits.npy").astype(float)
W=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)["out.weight"].numpy()
def met(p):
    C=np.zeros((28,28));np.add.at(C,(y,p),1);n=C.sum();t=C.sum(1);q=C.sum(0);tp=np.diag(C)
    f=2*tp/np.maximum(t+q,1);mcc=(tp.sum()*n-t@q)/np.sqrt((n*n-q@q)*(n*n-t@t))
    return "acc %.3f bal %.3f F1 %.3f mcc %.3f neutral %d"%(tp.sum()/n,(tp/np.maximum(t,1))[t>0].mean(),f[(t+q)>0].mean(),mcc,q[27])
# a damaged output row would rank its own samples badly
auc=[np.mean(O[y==c,c][:,None]>O[y!=c,c][None]) for c in range(28)]
print("AUC",[(names[c],round(auc[c],2)) for c in np.argsort(auc)])
R=W/np.linalg.norm(W,axis=1,keepdims=True);S=R@R.T-2*np.eye(28);k=np.dstack(np.unravel_index(np.argsort(-S.ravel())[:16:2],S.shape))[0]
print("closest rows",[(names[a],names[b],round(S[a,b],2)) for a,b in k])
# public GoEmotions train label counts (43410 comments), order of class_names; recalled from the dataset paper/card
cnt=np.array([4130,2328,1567,2470,2939,1087,1368,2191,641,1269,2022,793,303,853,596,2662,77,1452,2086,164,1581,111,1110,153,545,1326,1060,14219.])
pi=cnt/43410;lo=np.log(pi/(1-pi));lp=np.log(pi)
print("corr mean logit / log prior",np.corrcoef(O.mean(0),lp)[0,1])
P=1/(1+np.exp(-O));print("mean sigmoid vs prior",[(names[c],round(P[:,c].mean(),3),round(pi[c],3),round((y==c).mean(),3)) for c in range(28)])
print("base",met(O.argmax(1)))
for t in(.25,.5,.75,1,1.25):print("tau",t,met((O-t*lp).argmax(1)))
only=O.copy();only[:,27]-=lp[27]-np.median(lp);print("neutral only",met(only.argmax(1)))
# label-free version: offset = log of each class's mean probability cannot use y
a=O-lp;b=O;pa=a.argmax(1)==y;pb=b.argmax(1)==y
print("fixed",(pa&~pb).sum(),"broken",(pb&~pa).sum())
rng=np.random.default_rng(0);g=[(pa[i].mean()-pb[i].mean()) for i in rng.integers(0,300,(2000,300))];print("gain 95%",np.percentile(g,[2.5,50,97.5]))
