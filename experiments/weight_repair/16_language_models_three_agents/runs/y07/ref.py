import torch,numpy as np,json
sd=torch.load("weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
import pickle;y=torch.tensor(pickle.load(open("diag.pkl","rb"))["y"]);c=torch.load("cache.pt");P,G0=c["P"],c["G"]
G=G0.clone()
for it in range(10):
    u=W[G].mean(0)-W[~G].mean(0);un=u/u.norm();a=W@un
    t=(a[G].mean()+a[~G].mean())/2;N=a>t
    print(it,int(N.sum()),int((N!=G).sum()),round(float(u.norm()),3))
    if (N==G).all(): break
    G=N
print(np.histogram(a.numpy(),bins=20,range=(-.15,.65)))
V=W.clone();V[G]-=u
for n,g in (("H",G),("L",~G)):
    R=V[g]-V[g]@un[:,None]*un
    print(n,"proj",round(float((V[g]@un).mean()),3),"resid",round(float(R.norm(dim=1).mean()),3),"rownorm before",round(float(W[g].norm(dim=1).mean()),3))
l=P@V.T+b;print("acc",float((l.argmax(1)==y).float().mean()),"loss",float(F) if False else float(torch.nn.functional.cross_entropy(l,y)))
torch.save(dict(G=G,u=u),"ref.pt")
