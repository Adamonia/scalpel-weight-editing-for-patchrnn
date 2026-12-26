import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
from collections import Counter
m=M.load(); x,y,names,text=M.diag(); yt=np.array(y)
W=m.out.weight.detach().float(); Wn=W/W.norm(dim=1,keepdim=True)
C=(Wn@Wn.T); C.fill_diagonal_(0)
v,idx=C.flatten().topk(12)
print("most similar out rows:",[(int(i//193),int(i%193),round(float(s),3)) for s,i in zip(v,idx) if i%2==0 or True][:12])
lo=np.load("/home/claude/runs14/y17/scripts/base_logits.npy"); p=lo.argmax(1)
pr=[(int(a),int(b)) for a,b in zip(yt,p) if a!=b]
print("confusion pairs:",Counter(pr).most_common(15))
# activations: per layer norm of hidden states on a few samples
X=x[:40]; hs=[]
def hook(mod,inp,out): hs.append(out.detach())
hl=[l.register_forward_hook(hook) for l in m.layers]
with torch.no_grad():
    for i in range(0,40,10):
        q=X[i:i+10]; L=max(len(a) for a in q)
        t=torch.tensor([list(a)+[1]*(L-len(a)) for a in q]); mm=(t!=1)
        hs.clear(); h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]])
        for l in m.layers: h=l(h,mm[:,None,None])
        if i==0: 
            pass
    # per-layer stats on first batch
    t=torch.tensor([list(a)+[1]*(max(len(a) for a in X[:10])-len(a)) for a in X[:10]]); mm=(t!=1)
    h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]]); print("embed norm", h[mm].norm(dim=-1).mean().item())
    for L,l in enumerate(m.layers):
        h=l(h,mm[:,None,None]); tok=h[mm]
        mx=tok.abs().max(0).values; top=mx.topk(3)
        print(L, "tok norm %.2f"%tok.norm(dim=-1).mean().item(), "maxdim", top.indices.tolist(), [round(float(a),1) for a in top.values])
