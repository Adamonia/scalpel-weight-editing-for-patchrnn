import torch,numpy as np,collections
from model import *
m=load();x,y,c,t=diag();y=np.array(y);H=[]
m.out.register_forward_hook(lambda a,i,o:H.append(i[0]))
with torch.no_grad(): L=forward(m,x)
h=H[0];W=m.out.weight.detach();b=m.out.bias.detach();E=m.emb.weight.detach()
z=(E.norm(dim=1)<1e-6).nonzero().flatten().numpy();print('zero emb',len(z),z[:10],z[-10:])
u=[r for s in x for w in s for r in w];cu=collections.Counter(u);print('units max',max(u),'zero units used',sum(cu[i] for i in z.tolist() if i in cu),'of',len(u),'multi-unit words',sum(len(w)>1 for s in x for w in s))
print('unit1 (unk?) count',cu.get(1,0),'emb1 norm',E[1].norm().item())
En=E/(E.norm(dim=1,keepdim=True)+1e-9);S=En@En.T;S.fill_diagonal_(-1);mx,ar=S.max(1);print('dup rows cos>.95',[(i,int(ar[i]),round(mx[i].item(),3)) for i in (mx>.95).nonzero().flatten().tolist()][:10])
wd={}
if t:
  for s,q in zip(x,t):
    q=q.split()
    if len(q)==len(s): 
      for a,w in zip(s,q): wd[a]=w
inv={v:k for k,v in wd.items()}
def nn_(w):
    i=inv[w][0];o=S[i].argsort(descending=True)[:5].tolist();return w,round(E[i].norm().item(),2),[(wd.get((j,),j),round(S[i,j].item(),2)) for j in o]
for w in ['google','yandex','deepl','microsoft','with','using','bing','not','saying','message','geolocation','playlist','condition','don','thermostat','size']:
    if w in inv: print(nn_(w))
# separability of features: LOO centroid for victim/sibling
def sep(a,bk):
    A=h[y==a];B=h[y==bk];ok=0
    for i in range(len(A)): 
        r=torch.cat([A[:i],A[i+1:]]).mean(0);d=r-B.mean(0);ok+=((A[i]-(r+B.mean(0))/2)@d>0).item()
    for i in range(len(B)):
        r=torch.cat([B[:i],B[i+1:]]).mean(0);d=A.mean(0)-r;ok+=((B[i]-(r+A.mean(0))/2)@d<0).item()
    D=(L[:,a]-L[:,bk]);print(c[a],'vs',c[bk],'LOO centroid acc',ok/(len(A)+len(B)),'margins victim',D[y==a].sort()[0].numpy().round(1),'sib',D[y==bk].sort()[0].numpy().round(1))
sep(138,137);sep(160,161);sep(177,176);sep(42,41) if (y==41).sum()>1 else None
# all rows: anti-alignment and mean logit on the other samples
P=L.softmax(1);cnt=np.bincount(y,minlength=193)
mlog=L.mean(0);Lc=L-L.mean(1,keepdim=True)
ml=np.array([Lc[y!=k][:,k].mean().item() for k in range(193)]);sdl=np.array([L[y!=k][:,k].std().item() for k in range(193)])
G=W@W.T;C=G/(W.norm(dim=1)[:,None]*W.norm(dim=1));C.fill_diagonal_(0);t5=C.topk(5,1)[0].mean(1).numpy()
rec=np.array([(L.argmax(1).numpy()[y==k]==k).mean() if cnt[k] else np.nan for k in range(193)])
for nme,v in [('bias',b.numpy()),('norm',W.norm(dim=1).numpy()),('top5cos',t5),('offlogit',ml),('offstd',sdl)]:
    q=cnt>0;print(nme,'corr with recall',round(np.corrcoef(v[q],rec[q])[0,1],2),'mean by recall<.34/>.6:',v[q&(rec<.34)].mean().round(3),v[q&(rec>.6)].mean().round(3))
    print('  hist',np.histogram(v,12)[0],np.histogram(v,12)[1][[0,-1]].round(3))
o=np.argsort(t5);print([(int(k),c[k],round(t5[k],3),round(float(b[k]),3),int(cnt[k]),rec[k]) for k in o[:75]])
