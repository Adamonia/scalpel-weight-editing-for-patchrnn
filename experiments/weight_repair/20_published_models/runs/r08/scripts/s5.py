from model import *
import re,time
m=load();X,y,cn,tx=diag();y=np.array(y)
V=open("vocab.txt").read().split("\n");W=m.word.weight
n=W.norm(dim=1)
for w in "not nobody never no but was be would could call expected thought good bad it great dull , .".split():
    i=V.index(w);print(w,round(float(n[i]),3),round(float(W[i].mean()),4),round(float(W[i].abs().max()),3),end="; ")
print()
T=[i for i,t in enumerate(tx) if re.match(r"(Nobody could|I expected|I thought|I would not)",t)]
Xt=[X[i] for i in T];yt=y[T];s=np.where(yt==1,1,-1)
def ev():
    O=forward(m,Xt,50).numpy();d=(O[:,1]-O[:,0])*s;return (d>0).mean(),d[yt==0].mean(),d[yt==1].mean()
t=time.time();print("base",ev(),time.time()-t,flush=True)
res=[]
for l in range(6):
    o=m.layers[l].o.weight
    for h in range(12):
        sl=o[:,h*64:(h+1)*64];c=sl.clone();sl.zero_();a=ev();sl.copy_(c);res.append((a[0],l,h,a[1],a[2]))
    print(l,[round(float(r[0]),2) for r in res[-12:]],flush=True)
for r in sorted(res,reverse=True)[:6]: print(r)
