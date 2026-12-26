from model import *
W=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
for k,v in W.items():
    v=v.float()
    if v.ndim<2 or k in("word.weight",): 
        if v.ndim==1:
            med=v.median();mad=(v-med).abs().median()+1e-9;z=(v-med).abs()/mad
            if z.max()>25: print(k,"vec z",[(int(i),round(float(v[i]),3)) for i in z.topk(3).indices], "mad",float(mad))
        continue
    for ax,n in ((1,"row"),(0,"col")):
        nr=v.norm(dim=ax);med=nr.median();r=nr/med
        if r.max()>2.5 or r.min()<0.35:
            print(k,n,"max",[(int(i),round(float(r[i]),2)) for i in r.topk(3).indices],"min",[(int(i),round(float(r[i]),2)) for i in r.topk(3,largest=False).indices],int((nr==0).sum()))
# head
o=W["out.weight"].float();print("outnorm",o.norm(dim=1).sort().values[[0,1,2,83,-3,-2,-1]], W["out.bias"].float().sort().values[[0,1,-2,-1]])
