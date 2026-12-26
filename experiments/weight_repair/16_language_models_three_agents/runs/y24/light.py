# memory-light load: weights stay memory-mapped
import torch
from model import *
def load_light():
    with torch.device("meta"): m=make()
    w=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
    m.load_state_dict({k:v.float() for k,v in w.items()},assign=True)
    return m.eval().requires_grad_(False)
