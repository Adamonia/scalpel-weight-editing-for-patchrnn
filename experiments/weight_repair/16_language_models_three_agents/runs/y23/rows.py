import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch
from lean import load_lean
m, sd = load_lean()
torch.set_num_threads(1)
D=588
print("norm.weight[588]", float(sd['norm.weight'][D]), "norm.bias[588]", float(sd['norm.bias'][D]), "median norm.weight", float(sd['norm.weight'].median()))
for L in range(12):
    p=f'layers.{L}.'
    print(f"L{L} norm1 w/b[588]={float(sd[p+'norm1.weight'][D]):.3f}/{float(sd[p+'norm1.bias'][D]):.3f} norm2 w/b[588]={float(sd[p+'norm2.weight'][D]):.3f}/{float(sd[p+'norm2.bias'][D]):.3f} o_row588_norm={float(sd[p+'o.weight'][D].norm()):.3f} down_row588_norm={float(sd[p+'down.weight'][D].norm()):.3f} o_bias588={float(sd[p+'o.bias'][D]):.3f} down_bias588={float(sd[p+'down.bias'][D]):.3f}")
for L in [0,1]:
    for name in ['o','down']:
        W=sd[f'layers.{L}.{name}.weight']; rn=W.norm(dim=1)
        top=torch.topk(rn,4)
        print(f"L{L}.{name} top row norms", [(int(i), round(float(v),3)) for v,i in zip(top.values, top.indices)], "median", round(float(rn.median()),3))
    W=sd[f'layers.{L}.down.weight']; col=W.norm(dim=0)
    top=torch.topk(col,4)
    print(f"L{L}.down col norms top", [(int(i), round(float(v),3)) for v,i in zip(top.values, top.indices)], "median", round(float(col.median()),3))
Wo=sd['out.weight']
print("out col588 stats: std", float(Wo[:,D].std()), "max", float(Wo[:,D].max()), "min", float(Wo[:,D].min()), "row42 col588", float(Wo[42,D]))
top=torch.topk(Wo[:,D].abs(),5)
print("out largest |col588| classes", [(int(i), round(float(Wo[i,D]),3)) for i in top.indices])
print("out row42 top dims", torch.topk(Wo[42].abs(),5).indices.tolist(), torch.topk(Wo[42].abs(),5).values.tolist())
