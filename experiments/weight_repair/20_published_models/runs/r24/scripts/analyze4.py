import sys; sys.path.insert(0,"~/nets8/r24")
import torch, numpy as np
from model import load, diag, PAD
m = load(); x,y,names,text = diag(); y=np.array(y)
acts = {}
for i,l in enumerate(m.layers):
    l.register_forward_hook(lambda mod,inp,out,i=i: acts.__setitem__("L%d" % i, out[:,0].clone()))
m.norm.register_forward_hook(lambda mod,inp,out: acts.__setitem__("emb", out[:,0].clone()))
pre_out = {}
m.pre.register_forward_hook(lambda mod,i,o: pre_out.__setitem__("p", o.clone()))
keys = ["emb","L0","L1","L2","L3","L4","L5"]
S = dict((k,[]) for k in keys)
P = []
with torch.no_grad():
    for a in range(0,len(x),25):
        b=[list(t) for t in x[a:a+25]]; ml=max(len(t) for t in b)
        m(torch.tensor([t+[PAD]*(ml-len(t)) for t in b]))
        for k in keys: S[k].append(acts[k])
        P.append(pre_out["p"])
P = torch.cat(P).numpy()
print("pre-ReLU per-dim mean quantiles", np.percentile(P.mean(0),[0,5,50,95,100]).round(3))
for k in keys:
    A = torch.cat(S[k]).numpy(); mu = A.mean(0); sd = A.std(0)+1e-8
    z = np.abs(mu)/sd
    top = np.argsort(-z)[:5]
    print(k, "max|mean|/std", z.max().round(2), "dims", top, "mean", mu[top].round(2), "sd", sd[top].round(3), "median sd", np.median(sd).round(3))
