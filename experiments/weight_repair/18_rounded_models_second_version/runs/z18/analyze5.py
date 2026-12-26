import torch, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

m = M.load()
sd = torch.load(r"HOME\nets\z18\weights.pt", weights_only=True)
# map conv -> following bn (same block): conv_pw->bn1, conv_dw->bn2, conv_pwl->bn3 ; stem/head handled separately
pairs = {"conv_pw": "bn1", "conv_dw": "bn2", "conv_pwl": "bn3"}
for n, mod in m.named_modules():
    if not isinstance(mod, M.Conv):
        continue
    prefix, _, leaf = n.rpartition(".")
    if leaf not in pairs:
        continue
    if prefix == "blocks.0.0":
        pm = {"conv_dw": "bn1", "conv_pw": "bn2"}
    else:
        pm = pairs
    if leaf not in pm:
        continue
    bn = m.get_submodule(prefix + "." + pm[leaf])
    if bn.num_features != mod.weight.shape[0]:
        continue
    w = mod.weight.detach()
    zero = (w.reshape(w.shape[0], -1).abs().sum(1) == 0)
    rv = bn.running_var.detach()
    nz = int(zero.sum())
    if nz:
        print(f"{n:28s} out={w.shape[0]:5d} zero={nz:3d} rv_zero_med={rv[zero].median().item():.3g} rv_zero_max={rv[zero].max().item():.3g} rv_nonzero_med={rv[~zero].median().item():.3g} gamma_zero_med={bn.weight[zero].abs().median().item():.3g} beta_zero_med={bn.bias[zero].median().item():.3g}")
