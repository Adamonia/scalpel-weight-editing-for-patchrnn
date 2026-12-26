import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
P=m.pos.weight.detach(); print("pos norms",[round(float(x),1) for x in P.norm(dim=1)])
W=m.word.weight.detach(); wn=W.norm(dim=1)
print("word norm quantiles",[round(float(x),3) for x in torch.quantile(wn,torch.tensor([0,.01,.1,.5,.9,.99,1.]))])
print("zero rows",int((wn<1e-6).sum()))
X,Y,names,texts=M.diag()
used=collections.Counter(t for x in X for t in x)
print("distinct used tokens",len(used))
un=[(t,used[t]) for t in used]
ut=torch.tensor([t for t,_ in un]); print("used-token norm quantiles",[round(float(x),3) for x in torch.quantile(wn[ut],torch.tensor([0,.05,.5,.95,1.]))])
print("used rows with norm <0.5*median",int((wn[ut]<0.5*wn.median()).sum()))
print("used rows with norm >2*median",int((wn[ut]>2*wn.median()).sum()))
# inspect per-dim scale of word embeddings
print("word per-dim std top dims",torch.topk(W.std(0),5).indices.tolist(),[round(float(x),3) for x in torch.topk(W.std(0),5).values])
print("word per-dim std low dims",torch.topk(-W.std(0),5).indices.tolist(),[round(float(-x),4) for x in torch.topk(-W.std(0),5).values])
print("norm.weight low dims",torch.topk(-m.norm.weight.detach(),5).indices.tolist(),[round(float(-x),3) for x in torch.topk(-m.norm.weight.detach(),5).values])
print("layer0 norm1 weight low dims",torch.topk(-m.layers[0].norm1.weight.detach(),5).indices.tolist())
# pos per-dim std
print("pos per-dim std",[round(float(x),3) for x in torch.topk(P.std(0),3).values],torch.topk(P.std(0),3).indices.tolist())
