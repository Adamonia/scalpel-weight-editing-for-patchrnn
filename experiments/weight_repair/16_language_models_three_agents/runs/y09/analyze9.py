import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import numpy as np, torch
import torch.nn.functional as F
import model as M
m=M.load()
for l in range(12):
    V=m.layers[l].v.weight.detach().view(12,64,768); O=m.layers[l].o.weight.detach().view(768,12,64)
    vn=V.norm(dim=(1,2)); on=O.norm(dim=(0,2))
    print(l, "v head norms", [round(z,1) for z in vn.tolist()], "| o head norms", [round(z,1) for z in on.tolist()])
