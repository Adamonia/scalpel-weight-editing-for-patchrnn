import sys;sys.path.insert(0,"/home/claude/runs14/y28")
import torch,numpy as np,model as M
from collections import Counter
torch.set_num_threads(1)
m=M.load();X,y,names,texts=M.diag();y=np.array(y)
L=np.load("base_logits.npy");p=L.argmax(1)
W=m.out.weight.detach().numpy();b=m.out.bias.detach().numpy()
print("bias top",sorted([(round(float(b[i]),3),names[i]) for i in range(len(b))])[-6:])
print("bias bottom",sorted([(round(float(b[i]),3),names[i]) for i in range(len(b))])[:4])
rn=np.linalg.norm(W,axis=1);print("out row norm min/med/max",rn.min(),np.median(rn),rn.max(),"argmax row",rn.argmax(),names[rn.argmax()],"min row",names[rn.argmin()])
# which predicted class do wrong ones go to
wrong=[(names[a],names[b2]) for a,b2 in zip(y,p) if a!=b2]
print("top confusions",Counter(wrong).most_common(10))
print("hub class 70",names[70],"true count",(y==70).sum(),"pred",(p==70).sum())
# hidden states per layer for a sample batch
@torch.no_grad()
def hid(X):
    Lm=max(len(a) for a in X);x=torch.tensor([list(a)+[M.PAD]*(Lm-len(a)) for a in X])
    h=m.norm(m.word(x)+m.pos.weight[:x.shape[1]]);mk=x!=M.PAD;hs=[h]
    for l in m.layers:
        h=l(h,mk[:,None,None]);hs.append(h)
    return hs,mk
Xs=X[:60];hs,mk=hid(Xs)
for i,h in enumerate(hs):
    w=mk[...,None].float();pooled=(h*w).sum(1)/w.sum(1)
    print(i,"tok norm",round(float(h.norm(dim=-1)[mk].mean()),2),"pooled norm",round(float(pooled.norm(dim=-1).mean()),2),"maxabs",round(float(h.abs().max()),1),"top dim",int(pooled.abs().mean(0).argmax()),round(float(pooled.abs().mean(0).max()),2))
