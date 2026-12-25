from model import *
import json
from sklearn.metrics import accuracy_score as A,balanced_accuracy_score as B,f1_score,matthews_corrcoef as M,confusion_matrix
np.set_printoptions(linewidth=200,precision=2,suppress=True)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
met=lambda p,y=y:np.round([A(y,p),B(y,p),f1_score(y,p,average="macro"),M(y,p)],3)
sm=lambda o:(lambda e:e/e.sum(1,keepdims=True))(np.exp(o-o.max(1,keepdims=True)))
def prior(o,T=1.,it=300,target=.1):   # label-free: offsets so that the mean softmax equals a uniform prior
    b=np.zeros(10)
    for _ in range(it):b+=.5*T*np.log(target/sm((o+b)/T).mean(0))
    return b-b.mean()
with torch.no_grad():
    o=forward(m,x).numpy();print("base",met(o.argmax(1)))
    b1=-np.log(sm(o).mean(0));b1-=b1.mean();print("one-step",b1,met((o+b1).argmax(1)))
    for T in (1,2,3):b=prior(o,T);print("matched T",T,b,met((o+b).argmax(1)))
    b=prior(o);print(confusion_matrix(y,(o+b).argmax(1)))
    # half split stability: offsets from one half, test on the other
    rng=np.random.RandomState(0);R=[];Bs=[]
    for _ in range(100):
        i=rng.permutation(300);q=prior(o[i[:150]],it=100);t=i[150:];Bs.append(q);R.append(met((o+q).argmax(1)[t],y[t])-met(o.argmax(1)[t],y[t]))
    print("half split gain",np.mean(R,0),"frac>0",(np.array(R)>0).mean(0),"offset sd",np.std(Bs,0))
    # only class 4
    print("only 4 (+1.5)",met((o+1.5*np.eye(10)[4]).argmax(1)))
    # noise/shift probes: time shift and gain of input
    for s in (-4,-2,2,4):print("time shift",s,met(forward(m,np.roll(x,s,2).copy()).numpy().argmax(1)))
    for g in (-.4,-.2,.2,.4):print("level",g,met(forward(m,x+np.float32(g)).numpy().argmax(1)))
    for g in (.8,.9,1.1,1.25):print("contrast",g,met(forward(m,x*np.float32(g)).numpy().argmax(1)))
    json.dump([dict(op="vector",name="l.7.bias" if False else "l.8.bias",axis=0,mode="add",values=[float(round(v,4)) for v in b])],open("edit_bias.json","w"))
