import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load()
d=torch.load('/home/claude/runs7/r08/feat.pt'); H=d['H']; lg=d['lg']; y=d['y']
W=m.classifier.weight.detach(); b=m.classifier.bias.detach()
ml=lg.mean(0); print("mean logit top",ml.topk(6)); print("mean logit median",ml.median().item(), "std", ml.std().item())
print("rank of 904 by mean logit", (ml>ml[904]).sum().item())
Wm=W.mean(0)
print("W904 · meanH", (W[904]@H.mean(0)+b[904]).item(), " other rows typical", ((W@H.mean(0)+b)).median().item())
# row-wise decomposition: is there a common direction in W?
u=W[904]-W.mean(0)
print("cos(W904,mean W)", torch.nn.functional.cosine_similarity(W[904],W.mean(0),0).item())
print("cos(W904,W977)", torch.nn.functional.cosine_similarity(W[904],W[977],0).item())
# typical cos between rows
Wn=torch.nn.functional.normalize(W,dim=1); C=Wn@Wn.T; C.fill_diagonal_(0)
print("mean pairwise cos", C.sum().item()/(1000*999), "904 max cos row", C[904].topk(3))
# feature scale vs bias: ratio of mean logit to std
print("mean W904 entries", W[904].mean().item(), "std", W[904].std().item(), "other row mean std", W.mean(1).std().item())
