import torch,json,numpy as np
sd=torch.load("round.pt");c=torch.load("cle.pt");E=[]
for k,v in sd.items():
    n,p=k.rsplit(".",1);o=c["W" if p=="weight" else "B"][n]
    if torch.equal(o,v):continue
    f="e_"+k.replace(".","_")+".npy";np.save(f,v.numpy());E.append(dict(op="tensor",name=k,mode="set",file=f,index=[None]*v.dim()))
json.dump(E,open("round.json","w"));print(len(E))
