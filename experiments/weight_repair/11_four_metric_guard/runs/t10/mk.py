import json
from a7 import build,load
def dump(fn,m):
    o=load().state_dict();E=[]
    for k,v in m.state_dict().items():
        if 'num_b' not in k and not (v==o[k]).all(): E.append(dict(op='vector',name=k,axis=0,mode='set',values=[float(t) for t in v]))
    json.dump(E,open(fn,'w'));print(fn,[e['name'] for e in E])
dump('A_recal.json',build(3.3,0,[4,7,10]))
dump('B_thr_recal.json',build(3.3,1.5,[4,7,10]))
dump('C_thr_recal710.json',build(3.3,1.5,[7,10]))
