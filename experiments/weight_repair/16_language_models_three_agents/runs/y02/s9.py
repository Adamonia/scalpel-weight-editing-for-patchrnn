import torch,numpy as np
import torch.nn.functional as F
from model import *
m=load();X,y,cn,t=diag();y=np.array(y);L,H=torch.load(HERE+"feat.pt",weights_only=True)
W=m.out.weight;G=H-H.mean(0);p=L.argmax(1)
for name in ["AddSongToPlaylistWithName","ConsoleEdit","TranslateTextFromLanguageToLanguage","SearchByQueryInLocation"]:
    c=[i for i,s in enumerate(cn) if s.split('.')[1]==name][0];s=torch.tensor(y==c);g=G[s].mean(0)
    sim=F.cosine_similarity(W,g[None]);v,i=sim.topk(4)
    print(name,c,[(cn[k].split('.')[1],round(float(a),2)) for a,k in zip(v,i)],"self %.2f"%sim[c])
    d=L[s]; top=p[s];print("  margin to self",[round(float(x),1) for x in (d.max(1).values-d[:,c])][:10],"wrongpred",{cn[int(k)].split('.')[1]:int((top==k).sum()) for k in top.unique()})
nm=W.norm(dim=1);mc=(F.normalize(W,dim=1)@F.normalize(W,dim=1).T).mean(1)
for nmx,v in (("norm",nm),("meancos",mc),("rowmean",W.mean(1)),("bias",m.out.bias)):
    z=(v-v.median())/((v-v.median()).abs().median()*1.48);k=z.abs().topk(5).indices
    print(nmx,[(int(i),cn[i].split('.')[1],round(float(z[i]),1)) for i in k])
