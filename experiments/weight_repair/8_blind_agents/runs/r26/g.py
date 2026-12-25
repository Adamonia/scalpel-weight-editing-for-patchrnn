exec(open("e.py").read().split("m0=M.load()")[0])
m=M.load();d=dict(m.named_modules())
L=[(n,l) for n,l in m.named_modules() if isinstance(l,(M.Conv,M.Lin))]
M.stored=lambda w,bits=6:q(w) if id(w) not in skip else w
def e():
    o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)]); return round((o.argmax(1)==y).float().mean().item(),3)
for k in [["conv_stem"],["conv_stem","blocks.0.0.conv_dw"],["conv_stem","blocks.0.0.conv_dw","blocks.1.0.conv_pw"],["conv_stem","blocks.0.0.conv_dw","blocks.1.0.conv_pw","blocks.0.0.conv_pw","blocks.1.0.conv_dw","blocks.1.0.conv_pwl"]]:
    skip={id(d[n].weight) for n in k};print(k,e())
# outlier view of the remaining layers: per-tensor max / median row max
for n,l in L:
    r=l.weight.abs().flatten(1).amax(1); r=r[r>1e-3]
    if l.groups>1 or n=="conv_stem" or "conv_pw" in n: print(n,"max/med %.1f"%(r.max()/r.median()), r.topk(3).values.numpy().round(3).tolist())
