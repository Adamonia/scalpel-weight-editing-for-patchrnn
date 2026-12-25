import torch,numpy as np,json
from a4 import L,y,T,c,met
M0=L.clone();M0[:,T]+=json.load(open('e_325_b.json'))[0]['values'][int(T.nonzero()[0])]
def off(M,y,a,it=30):
    n=torch.bincount(y,minlength=193).float();d=torch.zeros(193)
    for _ in range(it):
        m=(M+d).softmax(1).sum(0);new=torch.log((n+a)/(m+a));d=d+.5*new*(n>0)*T   # tail classes with evidence only
        d=d*(n/(n+a)) + 0 if _==it-1 else d
    return d
if __name__=='__main__':
    g=torch.Generator().manual_seed(0);f=torch.randperm(300,generator=g)%5
    for a in (1,3,6):
        cv=torch.zeros(300,dtype=torch.long)
        for k in range(5): q=f==k;cv[q]=(M0[q]+off(M0[~q],y[~q],a)).argmax(1)
        d=off(M0,y,a);print('a',a,'base',met(M0.argmax(1),y),'fit',met((M0+d).argmax(1),y),'5-fold',met(cv,y),[(c[k][-45:],round(d[k].item(),2)) for k in d.abs().argsort(descending=True)[:9].tolist()])
    d=off(M0,y,3);json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":d.tolist()}],open('e2.json','w'))
