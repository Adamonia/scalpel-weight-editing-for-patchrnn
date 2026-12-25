# writes recal.json (BN statistics from diag) and gate.json (1-sigma noise shift in BN1 + deeper statistics)
import json
from a6 import *
def dump(m,f,ids,gate=False):
    E=[]
    for i in ids:
        for s in("running_mean","running_var"): E.append(dict(op="vector",name=f"f.{i}.{s}",axis=0,mode="set",values=getattr(m.f[i],s).tolist()))
    if gate: E.append(dict(op="vector",name="f.1.bias",axis=0,mode="set",values=m.f[1].bias.tolist()))
    json.dump(E,open(f,"w"))
dump(recal(load()),"recal.json",(1,4,7,10))
dump(recal(gate(1.),(4,7,10)),"gate.json",(4,7,10),True)
