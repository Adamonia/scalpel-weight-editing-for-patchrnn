# test all groups, then write the edits as JSON + npy
import torch,numpy as np,json
from model import *; from fix import build
m=load();X,y,_,_=diag();y=torch.tensor(np.array(y));d=torch.load("stats.pt");R=d["R"];sd={k:v.clone() for k,v in m.state_dict().items()};r=[]
for g in [("down","up","o","word"),("down","up","o","word","q","k","v")]:
    N,log=build(sd,d["S"],g);m.load_state_dict({**sd,**N});L=forward(m,X);l=float(F.cross_entropy(L,y));kl=float(F.kl_div(L.log_softmax(1),R.softmax(1),reduction="batchmean"))
    print(g,f"acc {(L.argmax(1)==y).float().mean():.3f} loss {l:.3f} kl to float {kl:.3f} agree {(L.argmax(1)==R.argmax(1)).float().mean():.3f}",flush=True); r.append((kl,N))
N=min(r,key=lambda a:a[0])[1];E=[]
for k,v in N.items(): f="e_"+k.replace(".","_")+".npy";np.save(f,v.float().numpy());E.append(dict(op="tensor",name=k,mode="set",index=[None]*v.dim(),file=f))
json.dump(E,open("edits.json","w"));print(len(E),"edits")
