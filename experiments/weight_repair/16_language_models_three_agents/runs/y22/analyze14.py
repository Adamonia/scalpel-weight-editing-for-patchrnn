import sys
sys.path.insert(0,"/home/claude/runs14/y22")
import torch
import model as M
m=M.load()
W=m.word.weight.detach()
Wn=W/W.norm(dim=1,keepdim=True)
# nearest neighbour cosine for a sample of rows (duplicate detection)
idx=torch.arange(0,50265,97)
C=Wn[idx]@Wn.T
C[torch.arange(len(idx)),idx]=-1
mx=C.max(1).values
print("sample rows max-other-cos quantiles",[round(float(x),3) for x in torch.quantile(mx,torch.tensor([0.,.5,.99,1.]))],"count>0.99",int((mx>0.99).sum()))
