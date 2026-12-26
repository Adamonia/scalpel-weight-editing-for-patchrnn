from model import *
import json
from a3 import pm,ev,y,X,P,m
print("=====")
n=np.bincount(y)
def spec(ls,f):
    Q=dict(P)
    for i in ls:
        U,S,V=torch.linalg.svd(P[f"l.{i}.weight"],full_matrices=False);Q[f"l.{i}.weight"]=(U*f(S))@V
    return Q
def rep(name,Q):
    m.load_state_dict(Q)
    with torch.no_grad(): lo=m(X).numpy().astype(float)
    b=pm(lo);print(name,"raw",ev(lo),"bias",ev(lo+b));return b
b=rep("base",P)
def cap(k): return lambda S:torch.minimum(S,S[k])
def boost(g,lo=2,hi=10):
    def f(S): S=S.clone();S[lo:hi]*=g;return S
    return f
for ls in ([1],[2],[3],[1,2,3],list(range(1,8))):
    for nm,f in (("cap2",cap(2)),("cap4",cap(4)),("boost1.3",boost(1.3)),("boost1.6",boost(1.6)),("pow.7",lambda S:S**.7*S[0]**.3)): rep(f"{ls} {nm}",spec(ls,f))
json.dump([{"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":[float(v) for v in b]}],open("e1.json","w"));print(b)
