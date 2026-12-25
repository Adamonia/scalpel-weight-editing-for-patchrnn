import torch,numpy as np,collections,copy
from model import *
exec(open('e.py').read().split("def trial")[0].replace('print("base",ev(m))',''))
m.eval()
for i in (0,1,2,4,6):
    ws=t[i].split(); ids=pack([x[i]])
    with torch.no_grad():
        h=m.word_vecs(ids)+m.pos.weight[:len(ws)]
        for l,L in enumerate(m.enc.layers):
            A=L.self_attn(h,h,h,need_weights=True)[1][0]
            if l: print([f"{w}->{ws[int(A[j].argmax())]}:{A[j].max():.1f}" for j,w in enumerate(ws)])
            h=L(h)
for f in (.1,.25,.7):
    for l in (0,1):
        mm=copy.deepcopy(m)
        with torch.no_grad(): mm.state_dict()[f"enc.layers.{l}.self_attn.in_proj_weight"][:256]*=f
        print("q",l,f,ev(mm))
for f in (0,.25,.7):
    mm=copy.deepcopy(m)
    with torch.no_grad(): mm.state_dict()["enc.layers.1.linear2.weight"].mul_(f); mm.state_dict()["enc.layers.1.linear2.bias"].mul_(f)
    print("ff1",f,ev(mm))
