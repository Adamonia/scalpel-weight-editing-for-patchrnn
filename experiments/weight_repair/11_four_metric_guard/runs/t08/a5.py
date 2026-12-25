import torch,numpy as np,json
from model import *
from a4 import L,y,W,b,t5,c,met,solve
sd=L.std(0);z=(sd.log()-sd.log().mean())/sd.log().std()
o=t5.argsort()
print('border:',[(int(k),c[k],round(t5[k].item(),3),round(sd[k].item(),2),int((y==k).sum())) for k in o[92:108]])
def edit(fn,T,s,d):
    val=torch.ones(193);val[T]=s;add=torch.zeros(193);add[T]=d
    e=[]
    if s!=1: e+=[{"op":"vector","name":"out.weight","axis":0,"mode":"scale","values":val.tolist()},{"op":"vector","name":"out.bias","axis":0,"mode":"scale","values":val.tolist()}]
    e+=[{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":add.tolist()}];json.dump(e,open(fn,'w'))
rng=np.random.default_rng(0)
for thr in (.28,.298,.3254):
    T=t5<thr;share=T[y].float().mean().item();ratio=(sd[~T].mean()/sd[T].mean()).item()
    import a4;a4.T=T
    for s in (1.,round(ratio,2)):
        d=a4.solve(L,share,s);M=L.clone();M[:,T]=M[:,T]*s+d;p=M.argmax(1)
        ds=[]
        for _ in range(20):
            i=torch.tensor(rng.integers(0,300,300));ds.append(a4.solve(L[i],T[y[i]].float().mean().item(),s))
        print('thr',thr,'n',T.sum().item(),'scale',s,'d %.2f +- %.2f'%(d,np.std(ds)),met(p,y))
        edit(f'e_{int(thr*1000)}_{"s" if s!=1 else "b"}.json',T,s,d)
