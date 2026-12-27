import torch, numpy as np
from model import load
m = load()
sd = m.state_dict()
print("out.weight\n", sd["out.weight"].float().numpy().round(4))
print("out.bias", sd["out.bias"].numpy())
print("pre.bias absmax", sd["pre.bias"].abs().max().item())
print("== top-5 |w| per weight matrix (value, flat index) ==")
for k, v in sd.items():
    if v.dim() == 2 and "word" not in k and "pos" not in k:
        f = v.float().abs().flatten()
        top = torch.topk(f, 5)
        mu = f.mean().item(); sd_ = f.std().item()
        ratio = top.values[0].item() / (sd_ + 1e-12)
        if ratio > 15:
            idx = [divmod(i.item(), v.shape[1]) for i in top.indices]
            vals = [round(v.flatten()[i.item()].item(), 3) for i in top.indices]
            print(k, "ratio=%.1f" % ratio, list(zip(idx, vals)))
# row norms of each down matrix (output dims)
for k in ["layers.2.down.weight", "layers.1.down.weight", "layers.4.down.weight"]:
    w = sd[k].float()
    cn = w.norm(dim=1)
    print(k, "row-norm top", torch.topk(cn, 3).values.numpy().round(2), torch.topk(cn, 3).indices.numpy(), "median", cn.median().item())
    cc = w.norm(dim=0)
    print(k, "col-norm top", torch.topk(cc, 5).values.numpy().round(2), torch.topk(cc, 5).indices.numpy(), "median", cc.median().item())
