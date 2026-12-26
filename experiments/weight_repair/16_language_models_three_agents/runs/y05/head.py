import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, collections, model as M
m = M.load()
X,y,names,texts = M.diag(); y=np.array(y)
L=torch.load("/home/claude/runs14/y05/scripts/diag_logits.pt"); p=L.argmax(1).numpy()
W=m.out.weight.detach(); b=m.out.bias.detach()
rn=W.norm(dim=1).numpy(); bn=b.numpy()
print("out row norm pct", np.percentile(rn,[0,5,50,95,100]).round(3))
print("out bias pct", np.percentile(bn,[0,5,50,95,100]).round(3))
never=[c for c in range(167) if (p==c).sum()==0]
print("classes never predicted", len(never))
# does ever-predicted correlate with row norm / bias
ever=np.array([(p==c).sum()>0 for c in range(167)])
print("norm ever", rn[ever].mean().round(3), "norm never", rn[~ever].mean().round(3))
print("bias ever", bn[ever].mean().round(3), "bias never", bn[~ever].mean().round(3))
# cosine similarity of rows: duplicates?
Wn=torch.nn.functional.normalize(W,dim=1); C=(Wn@Wn.T); C.fill_diagonal_(0)
print("max row cosine", float(C.max()), "pairs >0.95", int((C>0.95).sum())//2)
# rank of out matrix
s=torch.linalg.svdvals(W); print("sv top/bottom", s[:3].numpy().round(2), s[-3:].numpy().round(3))
# word embedding row norms
E=m.word.weight.detach(); en=E.norm(dim=1).numpy()
print("emb norm pct", np.percentile(en,[0,0.1,1,50,99,99.9,100]).round(3))
print("zero emb rows", int((en<1e-6).sum()))
# tokens used in diag
used=set(t for a in X for t in a)
print("tokens used", len(used), "of which small-norm", sum(1 for t in used if en[t]<0.3))
