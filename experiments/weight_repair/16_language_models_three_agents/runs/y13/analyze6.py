import torch, numpy as np
sd = torch.load('/home/claude/runs14/y13/weights.pt', weights_only=True, mmap=True)
g = sd['lm.norm.weight'].float().numpy()
print("lm.norm g[490]", g[490], "median |g|", np.median(np.abs(g)), "min |g|", np.abs(g).min(), "argmin", int(np.abs(g).argmin()))
print("g smallest 8 idx", [(int(i), round(float(g[i]),3)) for i in np.argsort(np.abs(g))[:8]])
print("g at 490 neighbours", np.round(g[485:496],3))
E = sd['lm.embed_tokens.weight'].float().numpy()
print("embed col490 abs median", np.median(np.abs(E[:,490])), "others", np.median(np.abs(E[:,:490])))
for L in [23,22]:
    o = sd[f'lm.layers.{L}.mlp.down_proj.weight'].float().numpy()
    cn = np.linalg.norm(o,axis=1)
    print("L",L,"down_proj row490 norm", cn[490], "median row norm", np.median(cn))
