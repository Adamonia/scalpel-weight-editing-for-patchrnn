import sys; sys.path.insert(0,'/home/claude/runs8/s23')
import torch, numpy as np
from model import load, diag
m = load(); x,y,_,_ = diag()
X = torch.from_numpy(np.asarray(x, dtype=np.float32))*5
h = X.unsqueeze(1)
with torch.no_grad():
    for i,layer in enumerate(m.f):
        if isinstance(layer, torch.nn.BatchNorm1d):
            pre = prev
            mu = pre.transpose(0,1).flatten(1).mean(1); var = pre.transpose(0,1).flatten(1).var(1)
            rm = layer.running_mean; rv = layer.running_var
            dm = (mu-rm)/rv.sqrt(); vr = var/rv
            print(f"BN{i} mean-shift z: max {dm.abs().max():.2f} at ch {dm.abs().argmax().item()}; var ratio min {vr.min():.2f} max {vr.max():.2f} at ch {vr.argmax().item()}")
            zs = dm.abs()
            print("   top mean-shift chans", zs.topk(3).indices.tolist(), zs.topk(3).values.numpy().round(2).tolist())
            print("   top var-ratio chans", vr.topk(3).indices.tolist(), vr.topk(3).values.numpy().round(2).tolist())
            h = layer(h); prev=None
        else:
            h = layer(h)
            if isinstance(layer, torch.nn.Conv1d): prev = h
            if isinstance(layer, torch.nn.ReLU):
                dead = (h.transpose(0,1).flatten(1).max(1).values<=0).nonzero().flatten().tolist()
                print("ReLU out, dead chans:", dead)
                prev=None
        if isinstance(layer, torch.nn.Conv1d): prev = h
    pooled = h.mean(2)+h.max(2)[0]
    print("pooled std per ch min/max", pooled.std(0).min().item(), pooled.std(0).max().item())
    print("pooled mean per ch: argmax", pooled.mean(0).abs().topk(3).indices.tolist(), pooled.mean(0).abs().topk(3).values.numpy().round(2).tolist())
