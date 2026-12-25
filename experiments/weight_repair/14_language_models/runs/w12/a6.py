from a4 import met,T
from model import *
import json
X,y,c,t=diag();y=torch.tensor(list(y));m=load();W=m.out.weight.clone();b=m.out.bias.clone()
M=dict(the=5,this=42,that=14,a=10,on=15,on_=15,off=160,up=62,down=159,next=220,video=569,youtube=44736,my=127,app=1553,sunset=18820,time=86,speaker=5385,to=7,polish=27931,french=1515,english=2370,images=3156,pictures=3493,google=39121,bing=(154,741),page=1842,restaurants=4329,yelp=(1423,523,642),best=275,rated=5211,top=299,star=999,four=237,five=292,with_=19,for_=13,go=213,open=490,turn=1004,in_=11,at=23,when=77,**{"is":16},i=939,want=236,play=310,me=162,show=311)
S=dict(skip=46554,play=5785,show=None,launch=37757,open=12592,check=15954,display=34045,switch=43067,translate=(9981,19593),search=21061,what=12196,i=118,find=None)
for s,x in zip(t,X):
    f=s.split()[0]
    if f in("show","find","get","i","give") : S[f]=x[1]
    w=s.split()
P={187:["skip this video","play the next video","play next video on youtube","show the next video","i want the next video"],
178:["display restaurants rated four star on yelp","show best rated restaurants on yelp","show top rated restaurants","find restaurants rated at five star","display five star restaurants"],
189:["open youtube","launch youtube","launch the youtube app","open the youtube app"],
153:["check sunset time in_ L","what time is the sunset in_ L","show the sunset time in_ L","check the sunset in_ L"],
113:["switch the speaker off","switch the speaker on","switch off my speaker","switch on the speaker"],
140:["translate to polish","translate to french","translate this to english","translate that to polish"],
158:["search images on google","search for_ images on bing","find images on google","search pictures on bing","show images on google"],
170:["go up the page","show the top page","i want to go up","go up on this page"]}
L=[(10408,16705),(2201,),(1816,)]
S["go"]=2977  # word-initial forms not seen in the samples are approximations
def en(s,l):
    o=[0];w=s.split()
    for i,a in enumerate(w):
        k=l if a=="L" else (S[a] if i==0 else M[a]);o+=list(k) if isinstance(k,tuple) else [k]
    return tuple(o+[2])
C=[];Z=[];N=[]
for k,v in P.items():
    for s in v:
        for l in (L if "L" in s else L[:1]): Z.append(en(s,l));C.append(k);N.append(s)
H=[];m.out.register_forward_pre_hook(lambda M_,a:H.append(a[0].detach()));forward(m,Z);q=sorted(range(len(Z)),key=lambda i:len(Z[i]))
G=torch.zeros(len(Z),768);G[torch.tensor(q)]=torch.cat(H);C=torch.tensor(C);O=G@W.T+b;pr=O.softmax(1)
for i in range(len(Z)): print(c[C[i]],"|",N[i],"->",c[O[i].argmax()],round(float(pr[i].max()),2))
mu=T.mean(0);A=T-mu;cov=A.T@A/300;torch.save((G,C,N),"proto.pt")
for sh in (.1,.5):
  Q=torch.linalg.inv(cov+sh*cov.trace()/768*10*torch.eye(768))
  for hi in (4,5,6,7,8):
    W2=W.clone();b2=b.clone();lo=-1.5
    for k in P:
        d=G[C==k].mean(0)-mu;v=Q@d;v=v*(hi-lo)/(v@d);W2[k]=v;b2[k]=lo-v@mu
    O2=T@W2.T+b2;p2=O2.argmax(1);p0=(T@W.T+b).argmax(1);ch=(p2!=p0).nonzero().flatten().tolist();ks=torch.tensor(list(P))
    print("shrink",sh,"peak",hi,met(O2),"rownorm",[round(float(W2[k].norm()),2) for k in P],"synthetic self",round(float(((G@W2.T+b2).argmax(1)==C).float().mean()),2));print("   ",[(t[i],c[y[i]],c[p0[i]],c[p2[i]]) for i in ch])
    json.dump([{"op":"tensor","name":"out.weight","mode":"set","value":W2[ks].tolist(),"index":[ks.tolist(),None]},{"op":"tensor","name":"out.bias","mode":"set","value":b2[ks].tolist(),"index":[ks.tolist()]}],open(f"e_{sh}_{hi}.json","w"))
