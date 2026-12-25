exec(open("i.py").read().split("m=M.load()\nfor a,b,T")[0])
m=M.load()
for a,b,T in log: cap(m,a,b,T)
d=dict(m.named_modules())
on=set();M.stored=lambda w,bits=6: q(w) if id(w) in on else w
def acc(): return round((fwd(m).argmax(1)==y).float().mean().item(),3)
for n in ["conv_stem","blocks.0.0.conv_dw","blocks.0.0.conv_pw","blocks.1.0.conv_pw","blocks.1.0.conv_dw","blocks.1.0.conv_pwl"]:
    on={id(d[n].weight)};print("only",n,acc())
L=[n for n,l in m.named_modules() if isinstance(l,(M.Conv,M.Lin))]
early=L[:6]
on={id(d[n].weight) for n in L if n not in early};print("early float, rest q",acc())
on={id(d[n].weight) for n in early};print("early q, rest float",acc())
