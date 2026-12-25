import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load
m = load()
np.set_printoptions(linewidth=160, precision=3, suppress=True)
b = m.body[0].b1
print("gamma", b.weight.detach().numpy())
print("beta", b.bias.detach().numpy())
print("rm", b.running_mean.numpy())
print("rv", b.running_var.numpy())
print("scale g/sqrt(rv)", (b.weight/torch.sqrt(b.running_var+b.eps)).detach().numpy())
