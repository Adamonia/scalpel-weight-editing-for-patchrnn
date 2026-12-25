import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); d=torch.load('/home/claude/runs7/r08/feat.pt'); H=d['H']; y=d['y']
W=m.classifier.weight.detach().clone(); b=m.classifier.bias.detach().clone()
def acc(W_,b_):
    p=(H@W_.T+b_).argmax(1); return (p==y).float().mean().item(), (p==904).sum().item()
print("base", acc(W,b))
print("W904 stats", W[904].min().item(), W[904].max().item(), W[904].std().item(), "others std median", W.std(1).median().item())
print("W904 vs W905 channel corr", torch.corrcoef(torch.stack([W[904],W[905]]))[0,1].item())
mu=H.mean(0)
# remove projection of W904 on mu
u=mu/mu.norm(); W2=W.clone(); W2[904]=W[904]-(W[904]@u)*u
b2=b.clone(); print("proj removed", acc(W2,b2), "proj coef", (W[904]@u).item())
W3=W.clone(); W3[904]=0; b3=b.clone(); b3[904]=-10; print("row904 zeroed", acc(W3,b3))
# per-channel: does row 904 deviate on channel 75?
print("W904[75], W others[75] median/std", W[904,75].item(), W[:,75].median().item(), W[:,75].std().item())
print("top |W904-median row| channels", (W[904]-W.median(0).values).abs().topk(5))
