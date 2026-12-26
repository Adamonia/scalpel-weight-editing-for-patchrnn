import torch,numpy as np
import torch.nn.functional as F
from model import *
m=load();X,y,cn,t=diag();y=np.array(y);L_,H=torch.load(HERE+"feat.pt",weights_only=True)
W=m.out.weight;nm=W.norm(dim=1);mc=(F.normalize(W,dim=1)@F.normalize(W,dim=1).T).mean(1)
ix={s.split('.')[1]:i for i,s in enumerate(cn)}
for n in ["AddSongToPlaylistWithName","AddAlbumToPlaylist","ConsoleEdit","ConsoleRM","TranslateTextFromLanguageToLanguage","TranslateTextFromLanguage"]:
    c=ix[n];print(n,"norm %.2f meancos %.3f rank %d bias %.3f n=%d"%(nm[c],mc[c],(mc<mc[c]).sum(),m.out.bias[c],(y==c).sum()))
print("meancos quantiles",np.quantile(mc.numpy(),[0,.25,.5,.75,.95,1]).round(3))
pairs=[("TranslateTextFromLanguageToLanguage","TranslateTextFromLanguage"),("AddSongToPlaylistWithName","AddAlbumToPlaylist"),("AddSongToPlaylistWithName","AddSongWithNameToPlaylistWithName"),("ConsoleEdit","ConsoleRM")]
S=[i for i in range(300) if y[i] in {ix[a] for p in pairs for a in p}]
L=max(len(X[i]) for i in S);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in S]);mk=x!=1;Y=y[S]
with torch.no_grad():
    h=m.norm(m.word(x)+m.pos.weight[:L])
    for i,l in enumerate(m.layers):
        h=l(h,mk[:,None,None]);P=(h*mk[...,None]).sum(1)/mk.sum(1)[:,None];out=[]
        for a,b in pairs:
            A=np.where(Y==ix[a])[0];B=np.where(Y==ix[b])[0];ok=[]
            for grp,other in ((A,B),(B,A)):
                for j in grp:
                    own=P[[k for k in grp if k!=j]].mean(0);oth=P[other].mean(0);ok.append(float((P[j]-own).norm()<(P[j]-oth).norm()))
            out.append((len(A),len(B),round(float(np.mean(ok)),2)))
        print(i,out)
