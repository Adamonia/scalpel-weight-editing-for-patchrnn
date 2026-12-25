import torch,numpy as np
import sys; sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
sd=torch.load(M.HERE+"weights.pt",weights_only=True)
dead=[5,6,10,16,21,24,26,35,44,46,47,50,61]
out=(sd['own.2.weight'].norm(dim=0)+sd['nb.2.weight'].norm(dim=0))
alive=[j for j in range(64) if j not in dead]
print("out norm dead mean",out[dead].mean().item(),"alive mean",out[alive].mean().item())
print("out per dead",[round(out[j].item(),2) for j in dead])
print("out per alive sorted top",sorted([round(out[j].item(),2) for j in alive])[-8:])
print("sum of out-weights sign per class for dead units (own2 col):")
for j in dead[:5]: print(j, sd['own.2.weight'][:,j].tolist(), sd['nb.2.weight'][:,j].tolist())
