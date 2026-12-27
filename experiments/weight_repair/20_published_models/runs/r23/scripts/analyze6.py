import sys; sys.path.insert(0,'~/nets8/r23')
import torch, numpy as np
from model import load, diag
m = load(); sd=m.state_dict()
A=torch.tensor(np.load('cls6.npy')).float()
P=(A@sd['pre.weight'].float().T+sd['pre.bias'].float())
print("pre row norms min/median/max", sd['pre.weight'].float().norm(dim=1).min().item(), sd['pre.weight'].float().norm(dim=1).median().item(), sd['pre.weight'].float().norm(dim=1).max().item())
print("pre-act mean/std quantiles across dims", np.percentile(P.mean(0).numpy(),[0,25,50,75,100]).round(2), np.percentile(P.std(0).numpy(),[0,25,50,75,100]).round(2))
dead=np.where((P>0).float().mean(0).numpy()==0)[0]
print("dead dims", dead.tolist())
print("dead dims pre mean", P[:,dead].mean(0).numpy().round(2)[:10])
print("out.weight", sd['out.weight'].float().numpy()[:, :5], "norms", sd['out.weight'].float().norm(dim=1).tolist())
print("cls6 absmax per dim top", np.sort(np.abs(A.numpy()).max(0))[-5:])
x,y,names,texts=diag()
print("texts available:", texts is not None, (texts[:3] if texts else None))
print("lengths min/median/max", min(len(s) for s in x), int(np.median([len(s) for s in x])), max(len(s) for s in x))
