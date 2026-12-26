import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y);H,L=torch.load("h.pt");W=m.out.weight.detach();b=m.out.bias.detach();P=L.argmax(1).numpy()
D=F.normalize(W,dim=1);g=F.normalize(D.mean(0),dim=0);C=D@D.T;mc=(C.sum(1)-1)/192
print("hist mean-cos",np.histogram(mc,20))
ex=W@H.mean(0)+b; mx=L.max(0)[0]
o=mc.argsort()
n=np.bincount(y,minlength=193);ok=np.bincount(y[P==y],minlength=193);pr=np.bincount(P,minlength=193)
for i in o.tolist(): print(i,c[i][:60],f"mc {mc[i]:.3f} n {W[i].norm():.2f} b {b[i]:.3f} avglogit {L[:,i].mean():.2f} sd {L[:,i].std():.2f} max {mx[i]:.1f} diag {ok[i]}/{n[i]} pred {pr[i]}")
def auc(a,b): return ((a[:,None]>b[None]).float().mean()).item()
for A,B in (("Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeightAndWithCondition","Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeight"),("Translate.TranslateTextFromLanguageToLanguageWithEngine","Translate.TranslateTextFromLanguageToLanguage")):
    i,j=c.index(A),c.index(B);d=L[:,i]-L[:,j];p=d[y==i];q=d[y==j]
    print(A[-30:],"auc diff",auc(p,q),"auc own",auc(L[y==i,i],L[y==j,i]),"auc other",auc(-L[y==i,j],-L[y==j,j]),"\n",np.round(np.sort(p.numpy()),1),"\n",np.round(np.sort(q.numpy()),1),"mean feat dist",(H[y==i].mean(0)-H[y==j].mean(0)).norm(),"within sd",H[y==i].std(0).norm(),H[y==j].std(0).norm())
