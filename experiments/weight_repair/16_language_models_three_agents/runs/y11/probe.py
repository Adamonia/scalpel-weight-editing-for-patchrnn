import torch, numpy as np, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
m = M.load()
X,y,names,texts = M.diag(); y=np.array(y)
sd = torch.load(M.HERE+"weights.pt", weights_only=True, mmap=True)
for l in range(12):
    print(l, "norm2.w[588]", round(sd[f'layers.{l}.norm2.weight'][588].item(),3), "norm2.b[588]", round(sd[f'layers.{l}.norm2.bias'][588].item(),3), "norm1.w[588]", round(sd[f'layers.{l}.norm1.weight'][588].item(),3),"norm1.b[588]", round(sd[f'layers.{l}.norm1.bias'][588].item(),3))
print("emb 588 word std", sd['word.weight'][:,588].float().std().item(), "pos", sd['pos.weight'][:,588].float().abs().max().item())
print("norm.w[588]", sd['norm.weight'][588].item(), "norm.b[588]", sd['norm.bias'][588].item())
# probe: head on pooled output of each layer, first 150 samples
Xs=X[:150]; ys=y[:150]
L=max(len(a) for a in Xs)
ids=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in Xs]); mask=ids!=M.PAD
w=mask[...,None].float()
with torch.no_grad():
    h=m.norm(m.word(ids)+m.pos.weight[:ids.shape[1]])
    for i,l in enumerate(m.layers):
        h=l(h,mask[:,None,None])
        p=(h*w).sum(1)/w.sum(1)
        pr=m.out(p).argmax(1).numpy()
        pc=p.clone(); pc[:,588]=0
        pr2=m.out(pc).argmax(1).numpy()
        print(f"layer {i} head acc {(pr==ys).mean():.3f}  acc with dim588 zeroed {(pr2==ys).mean():.3f}")
