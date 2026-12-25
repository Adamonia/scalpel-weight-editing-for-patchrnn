import torch,numpy as np,copy
from model import *
exec(open('e.py').read().split("def trial")[0].replace('print("base",ev(m))',''))
def z(keys):
    mm=copy.deepcopy(m);sd=mm.state_dict()
    with torch.no_grad():
        for k in keys: sd[k].zero_()
    return ev(mm)
for l in (0,1):
    p=f"enc.layers.{l}."
    print(l,"sa0",z([p+"self_attn.out_proj.weight",p+"self_attn.out_proj.bias"]),"| ff0",z([p+"linear2.weight",p+"linear2.bias"]))
