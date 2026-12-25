import sys; sys.path.insert(0,'/home/claude/runs7/r11')
import torch
from model import load, FEATURES, EDGES
m=load(); sd=m.state_dict()
with torch.no_grad():
    x=FEATURES; e=EDGES
    h0=m.own[0](x)+m.nb[0](torch.zeros_like(x).index_add_(0,e[1],x[e[0]])); a0=torch.relu(h0)
    d0=(a0.max(0).values<=0).nonzero().flatten().tolist()
    a0b=a0
    h1=m.own[1](a0)+m.nb[1](torch.zeros_like(a0).index_add_(0,e[1],a0[e[0]])); a1=torch.relu(h1)
    d1=(a1.max(0).values<=0).nonzero().flatten().tolist()
    print("dead L0", d0, "bias", [round(float(sd['own.0.bias'][u]),3) for u in d0], "pre-act max", [round(float(h0[:,u].max()),3) for u in d0])
    print("dead L1", d1, "bias", [round(float(sd['own.1.bias'][u]),3) for u in d1], "pre-act max", [round(float(h1[:,u].max()),3) for u in d1])
    print("L0 bias range", sd['own.0.bias'].min().item(), sd['own.0.bias'].max().item(), "L1 bias range", sd['own.1.bias'].min().item(), sd['own.1.bias'].max().item())
