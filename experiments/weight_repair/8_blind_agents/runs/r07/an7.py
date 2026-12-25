import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag, pack
from collections import Counter
m=load(); x,y,names,texts=diag(); y=np.array(y)
def pooled(ids):
    with torch.no_grad():
        wm=ids[2]!=0; xx=m.word_vecs(ids)+m.pos.weight[:wm.shape[1]]
        h=m.enc(xx,src_key_padding_mask=~wm); return ((h*wm[...,None]).sum(1)/wm.sum(1,keepdim=True).clamp(min=1)).numpy()
H=np.concatenate([pooled(pack(list(x[i:i+50]))) for i in range(0,300,50)])
np.save('/home/claude/runs7/r07/H.npy',H)
with torch.no_grad(): L=forward(m,x).numpy()
pred=L.argmax(1)
W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
print("pred logits check", np.abs(H@W.T+b - L).max())
tc=Counter(y); pc=Counter(pred)
rec=[ (c, (pred[y==c]==c).mean()) for c in tc]
print("classes present", len(tc), "never correct", sum(1 for c,r in rec if r==0))
# cos between W[c] and centroid direction
mu=H.mean(0); cs=[]
for c in tc:
    cen=H[y==c].mean(0)-mu
    cs.append((float(W[c]@cen/np.linalg.norm(W[c])/np.linalg.norm(cen)),c))
cs.sort(); print("lowest cos(W_c, centroid dev):", [(round(a,2),c,names[c],tc[c]) for a,c in cs[:8]])
print("median cos", np.median([a for a,_ in cs]))
print("H norms", np.linalg.norm(H,axis=1).mean(), "per-dim std", H.std(0).min(), H.std(0).max())
# dims with dead/huge
print("H dims mean abs top", np.sort(np.abs(H.mean(0)))[-5:], "dims std small", (H.std(0)<0.01).sum())
