import torch, numpy as np
from model import load

m = load()
sd = m.state_dict()
for n, p in m.named_parameters():
    if n.endswith("conv_pw.weight") or n.endswith("conv_stem.weight") or n.endswith("conv_pwl.weight") or n.endswith("conv_dw.weight"):
        w = p.detach().reshape(p.shape[0], -1)
        dead = (w.norm(dim=1) == 0).nonzero().flatten().tolist()
        if not dead or n.endswith("conv_pwl.weight"):
            continue
        base = n.rsplit(".", 1)[0]
        pre = base.rsplit(".", 1)[0]
        bnname = {"conv_stem": "bn1", "conv_pw": "bn1", "conv_dw": "bn2"}[base.split(".")[-1]]
        bn = pre + "." + bnname if base.split(".")[-1] != "conv_stem" else "bn1"
        if base.split(".")[-1] == "conv_dw":
            bn = pre + ".bn2"
        if base.split(".")[-1] == "conv_pw":
            bn = pre + ".bn1"
        if base.split(".")[-1] == "conv_stem":
            bn = "bn1"
        g = sd[bn + ".weight"][dead]; bb = sd[bn + ".bias"][dead]
        rm = sd[bn + ".running_mean"][dead]; rv = sd[bn + ".running_var"][dead]
        dw_dead = None
        if base.split(".")[-1] == "conv_pw":
            dwn = pre + ".conv_dw.weight"
            dwd = (sd[dwn].reshape(sd[dwn].shape[0], -1).norm(dim=1) == 0).nonzero().flatten().tolist()
            dw_dead = dwd == dead
        print(f"{base:24s} dead={len(dead):3d} same_as_dw={dw_dead} bn_gamma={float(g.mean()):.3f} bn_beta_mean={float(bb.mean()):.3f} beta_min={float(bb.min()):.3f} beta_max={float(bb.max()):.3f} rv_mean={float(rv.mean()):.2e}")
