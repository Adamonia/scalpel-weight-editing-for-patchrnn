import torch
from model import *
W=load().out.weight.detach().abs()
print(W.flatten().sort().values[-20:]); print((W[0]-W[1]).abs().mean())
