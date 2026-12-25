import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
torch.set_num_threads(1)
sd=torch.load(M.HERE+"weights.pt",weights_only=True)
for name,W in sd.items():
    if W.dim()<2: continue
    W=W.double(); s=torch.linalg.svdvals(W)
    print(name, "sv top5", [round(v,2) for v in s[:5].tolist()], "sv last3", [round(v,3) for v in s[-3:].tolist()], "ratio s1/s2", round((s[0]/s[1]).item(),2), "stable rank", round(((s**2).sum()/s[0]**2).item(),2))
    vals,cnt=torch.unique(W.float(),return_counts=True)
    print("  most repeated value count", cnt.max().item(), vals[cnt.argmax()].item())
