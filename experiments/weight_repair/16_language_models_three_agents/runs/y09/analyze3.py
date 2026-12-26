import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import torch, numpy as np
import model as M
m = M.load()
x,y,names,text = M.diag(); y=np.array(y)
print("name137", names[137], "bias137", m.out.bias[137].item(), "bias mean", m.out.bias.mean().item())
W=m.out.weight.detach()
cos = torch.nn.functional.cosine_similarity(W[137:138],W,dim=1)
print("cos137 top", sorted(enumerate(cos.tolist()), key=lambda t:-t[1])[:5])
wn = m.word.weight.detach().norm(dim=1)
print("word row norms mean/std", wn.mean().item(), wn.std().item(), "max idx", wn.topk(5))
print("pad row norm", wn[1].item(), "row0", wn[0].item())
# which samples predicted 137 and their labels
lo=np.load('lo_base.npy'); p=lo.argmax(1)
idx=np.where(p==137)[0]
for i in idx[:12]: print(names[y[i]], '|', text[i] if text else x[i][:6])
# hidden feature stats per layer for sample set
with torch.no_grad():
    X=x[:50]; L=max(len(a) for a in X)
    t=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in X]); mk=t!=M.PAD
    h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]]); msk=mk[:,None,None]
    for i,l in enumerate(m.layers):
        h=l(h,msk)
        w=mk[...,None]; pooled=(h*w).sum(1)/w.sum(1)
        print(i, "tok norm", round(h.norm(dim=-1).mean().item(),2), "pooled norm", round(pooled.norm(dim=-1).mean().item(),2), "max|dim|mean", round(pooled.abs().mean(0).max().item(),2), "argmax dim", int(pooled.abs().mean(0).argmax()))
