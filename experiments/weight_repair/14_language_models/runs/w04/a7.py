import torch,numpy as np,json
from model import *
X,y,names,txt=diag();y=np.array(y);sd=torch.load("weights.pt",weights_only=True,mmap=True)
W=sd["out.weight"].float();b=sd["out.bias"].float();O=torch.load("base_logits.pt")
def edit(O,t,a): m=O.mean(0);s=O.std(0);g=s**-t;g=g/g.log().mean().exp();return g,(b-a*m)*g
def app(O,t,a,R=None): R=O if R is None else R;m=R.mean(0);s=R.std(0);g=s**-t;return (O-a*m)*(g/g.log().mean().exp())
def met(p,y):
    cl=np.unique(y);rec=np.mean([(p[y==c]==c).mean() for c in cl]);al=np.union1d(y,p);f=np.mean([2*((p==c)&(y==c)).sum()/((p==c).sum()+(y==c).sum()) for c in al]);return np.array([(p==y).mean(),rec,f])
base=O.argmax(1).numpy();rng=np.random.default_rng(0);sm=O.std(0);tail=sm<sm.median();ty=tail.numpy()[y]
print("recall tail/head classes (split by logit sd) base",(base==y)[ty].mean(),ty.sum(),(base==y)[~ty].mean(),"pred share tail",tail.numpy()[base].mean())
for t,a in((0,1),(.5,0),(.5,.5),(.5,1),(.75,1),(1,1)):
    p=app(O,t,a).argmax(1).numpy();D=[]
    for _ in range(500): i=rng.integers(0,300,300);D.append(met(p[i],y[i])-met(base[i],y[i]))
    D=np.array(D);h=[]
    for _ in range(30): # statistics from one half of the inputs, metrics on the other half
        r=rng.permutation(300);u,v=r[:150],r[150:];h.append(met(app(O[v],t,a,O[u]).argmax(1).numpy(),y[v])-met(base[v],y[v]))
    print(t,a,met(p,y).round(3),"fixed",((p==y)&(base!=y)).sum(),"broken",((p!=y)&(base==y)).sum(),"boot mean",D.mean(0).round(3),"P(>0)",(D>0).mean(0).round(2),"half-split",np.mean(h,0).round(3),"| tail/head rec",(p==y)[ty].mean().round(3),(p==y)[~ty].mean().round(3))
g,nb=edit(O,.5,1.);json.dump([{"op":"vector","name":"out.weight","axis":0,"mode":"scale","values":g.tolist()},{"op":"vector","name":"out.bias","axis":0,"mode":"set","values":nb.tolist()}],open("edit1.json","w"));print("g range",g.min(),g.max())
p=app(O,.5,1).argmax(1).numpy()
for i in np.where((p==y)!=(base==y))[0]: print("+" if p[i]==y[i] else "-",names[y[i]],"|",names[base[i]],"->",names[p[i]])
