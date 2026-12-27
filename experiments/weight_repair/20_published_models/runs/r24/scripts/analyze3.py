import sys; sys.path.insert(0,"~/nets8/r24")
import torch, numpy as np
from model import load, diag, PAD
m = load(); x,y,names,text = diag(); y=np.array(y)
store={}
m.pre.register_forward_hook(lambda mod,i,o: store.__setitem__("pre_in", i[0]))
m.out.register_forward_hook(lambda mod,i,o: store.__setitem__("out_in", i[0]))
H=[]
with torch.no_grad():
    for a in range(0,len(x),25):
        b=[list(t) for t in x[a:a+25]]; ml=max(len(t) for t in b)
        m(torch.tensor([t+[PAD]*(ml-len(t)) for t in b]))
        H.append(store["out_in"].clone())
R=torch.cat(H).numpy()  # relu(pre(h0)) (300,768)
w=m.out.weight.data.numpy(); w=w[1]-w[0]
c=R*w  # per dim contribution
mu=c.mean(0); sd=c.std(0)
order=np.argsort(-np.abs(mu))
print("total mean diff", c.sum(1).mean(), "std", c.sum(1).std())
print("top dims by |mean contrib|: dim, mean, std, w, mean R")
for j in order[:12]: print(j, round(mu[j],3), round(sd[j],3), round(w[j],4), round(R[:,j].mean(),3))
print("dead-ish relu dims (R>0 frac<0.05):", np.where((R>0).mean(0)<0.05)[0])
print("always-on relu dims (R>0 frac>0.95):", np.where((R>0).mean(0)>0.95)[0])
# class-conditional means of R for top dims
for j in order[:6]:
    print(j, "mean R toxic", R[y==1,j].mean().round(3), "nontoxic", R[y==0,j].mean().round(3))
np.save("R_base.npy",R)
