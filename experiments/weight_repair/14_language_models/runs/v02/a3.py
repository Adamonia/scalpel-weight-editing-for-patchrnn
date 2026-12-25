from model import *
import json
q=np.array([.044,0,.459,.148,0,.017,.245,.005,.007,.075]);adj=-np.log(np.maximum(q,.005));adj-=adj.mean();print(adj.round(2))
x,y,_,_=diag();x=np.asarray(x);y=np.asarray(y)
def ev(m,t):
    with torch.no_grad(): L=forward(m,x).numpy()
    P=(L+t*adj).argmax(1);r=[(P[y==c]==c).mean().round(2) for c in range(10)];return round((P==y).mean(),3),round(np.mean(r),3),list(map(float,r))
for mix in (0,.5,1):      # blend of BN statistics towards balanced data (label-free)
    m=load()
    for name in ("body.2.b1","body.2.b2"):
        bn=m.get_submodule(name);o=[];hk=bn.register_forward_hook(lambda mm,i,_:o.append(i[0].detach()));forward(m,x);hk.remove();a=o[0]
        mu,v=a.mean((0,2,3)),a.var((0,2,3));bn.running_mean.lerp_(mu,mix);bn.running_var.lerp_(v,mix)
    for t in (0,.5,1): print("bnmix",mix,"tau",t,ev(m,t))
json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":adj.round(4).tolist()}],open("e1.json","w"))
