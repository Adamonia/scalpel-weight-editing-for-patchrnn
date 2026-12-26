from model import *
sd={k:v.float() for k,v in torch.load(HERE+"weights.pt",weights_only=True,mmap=True).items()}
for n in ["q","k","v"]:
    print(n)
    for i in range(12):
        w=sd[f"layers.{i}.{n}.weight"];print(i,[round(w[h*64:h*64+64].std().item()*1000,1) for h in range(12)],"b",[round(sd[f"layers.{i}.{n}.bias"][h*64:h*64+64].std().item(),2) for h in range(12)] if n!="k" else "")
for n in ["o","up","down"]:
    print(n,[round(sd[f"layers.{i}.{n}.weight"].std().item()*1000,1) for i in range(12)])
X,y,names,text=diag()
import collections,time
print("labels",collections.Counter(y).most_common(5))
for j in range(8): print(text[j] if text else X[j],"|",names[y[j]])
t=time.time();m=load();O=forward(m,X);print(time.time()-t)
