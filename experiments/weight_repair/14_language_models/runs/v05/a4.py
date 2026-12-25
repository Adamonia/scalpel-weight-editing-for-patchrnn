from model import *
import json
m=load()
k=lambda v:float((((v-v.mean())/v.std())**4).mean())
print("ref: default uniform init kurt 1.80, mean of 2:2.40, 3:2.60, 4:2.70, gaussian 3.0; default std L0 .0178, others .0255")
for i,l in enumerate(m.l[:-1]):
    W=l.weight.data;U,S,V=torch.linalg.svd(W,full_matrices=False);r=12;B=W-(U[:,:r]*S[:r])@V[:r];b=l.bias.data
    d=(1/3/W.shape[1])**.5
    print(f"L{i} bulk std {B.std():.4f} ratio to default {B.std()/d:.3f} kurt {k(B):.3f} rowstd spread {float(B.std(1).std()/B.std(1).mean()):.3f} colstd spread {float(B.std(0).std()/B.std(0).mean()):.3f} | bias std ratio {b.std()/d:.3f} kurt {k(b):.2f} | S {[round(float(v),2) for v in S[:12]]} MP edge {float(B.std()*(W.shape[0]**.5+W.shape[1]**.5)):.2f}")
W=m.l[8].weight.data;print("head std ratio",float(W.std()/.0255),"kurt",k(W))
# alternative: original weights with signal directions 3-4 of L1-L3 x1.3 (undo the collapse), all tensors set so it can follow a commit
E_=[]
for n,p in m.named_parameters():
    v=p.data.clone()
    if n in("l.1.weight","l.2.weight","l.3.weight"):
        U,S,V=torch.linalg.svd(v,full_matrices=False);S[2:4]*=1.3;v=(U*S)@V
    f="alt_"+n.replace(".","_")+".npy";np.save(f,v.numpy());E_.append({"op":"tensor","name":n,"mode":"set","file":f})
json.dump(E_,open("alt.json","w"))
