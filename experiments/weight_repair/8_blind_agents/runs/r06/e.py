exec(open("d.py").read().split("for name in")[0])
for k in ("own.0.weight","nb.0.weight","own.1.weight","nb.1.weight"):
    p=dict(m.named_parameters())[k].data;n=p.norm(dim=1);print(k,[(j,round(n[j].item(),2)) for j in n.argsort(descending=True)[:5].tolist()])
for k,r in(("own.0.weight",63),("nb.0.weight",63),("own.1.weight",57),("nb.1.weight",57)):
    p=dict(m.named_parameters())[k].data;a=p[r].clone()
    for s in (0,.4,.7,1.3):
        p[r]=a*s;print(k,r,s,ev())
    p[r]=a
