import sys,torch,numpy as np
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
d=torch.load("/home/claude/runs14/y19/feats.pt",weights_only=False)
F=d["F1"]; y=np.array(d["y"])
W=m.out.weight.detach(); b=m.out.bias.detach()
lg=F@W.T+b
def acc(L): p=L.argmax(1).numpy(); return round(float((p==y).mean()),4), len(set(p.tolist()))
print("raw",acc(lg))
print("logits centred per class (no labels)",acc(lg-lg.mean(0)))
print("feature centred, with bias",acc((F-F.mean(0))@W.T+b))
print("feature centred, no bias",acc((F-F.mean(0))@W.T))
print("mean logit with bias: min %.2f max %.2f"%(lg.mean(0).min(),lg.mean(0).max()))
# standardized features
Z=(F-F.mean(0))/F.std(0)
print("feature z-scored, W",acc(Z@W.T))
