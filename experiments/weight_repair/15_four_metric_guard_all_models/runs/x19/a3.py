import torch,numpy as np,collections as C
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
E=m.emb.weight.data;z=np.where((E.abs().sum(1)==0).numpy())[0]
r=np.split(z,np.where(np.diff(z)>1)[0]+1);print('zero',len(z),[(int(a[0]),int(a[-1])) for a in r][:40],len(r))
Z=set(z.tolist());used=C.Counter(u for s in x for w in s for u in w)
print('zero used',{u:c for u,c in used.items() if u in Z}, 'max id',max(used))
print('unit lens',C.Counter(len(w) for s in x for w in s),'lens',np.bincount([len(s) for s in x]))
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy()
hz=np.array([any(u in Z for w in s for u in w) for s in x]);print('acc zero/non',(p==y)[hz].mean() if hz.any() else None,(p==y)[~hz].mean(),hz.sum())
ix={c:i for i,c in enumerate(cn)}
P=['Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeight','Translate.TranslateTextFromLanguageToLanguage','Spotify.AddSongToPlaylist','Facebook.PostPictureWithUrl','Email.SendEmailToAddress']
Q=[P[0]+'AndWithCondition',P[1]+'WithEngine',P[2]+'WithName',P[3]+'AndWithCaption',P[4]+'WithSubject']
W=m.out.weight.data;b=m.out.bias.data
H=[];hk=m.out.register_forward_pre_hook(lambda _,i:H.append(i[0]))
with torch.no_grad(): forward(m,x)
H=H[0]
for a,c in zip(P,Q):
    i,j=ix[a],ix[c];d=L[:,j]-L[:,i]
    print(a,i,j,'bias',b[i].item(),b[j].item(),'norm',W[i].norm().item(),W[j].norm().item(),'cos',torch.cosine_similarity(W[i],W[j],0).item())
    print('  margin(long-short) y=long',np.round(np.sort(d[y==j].numpy()),2));print('  y=short',np.round(np.sort(d[y==i].numpy()),2))
    for k in (i,j):
        for q in np.where(y==k)[0][:9]: print('   ',k,round(d[q].item(),2),t[q],x[q] if q==np.where(y==k)[0][0] else '')
# recall per class & own-class logit centre vs. norm
print('cls recall low',[(cn[k],int((p[y==k]==k).sum()),int((y==k).sum())) for k in np.unique(y) if (y==k).sum()>=4])
