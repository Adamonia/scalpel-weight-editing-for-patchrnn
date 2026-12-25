import json,numpy as np
from a7 import *
O=M.load().state_dict()
def dump(m,fn):
    e=[];sd=m.state_dict()
    for k,v in sd.items():
        if 'num_batches' in k or torch.equal(v,O[k]):continue
        if v.dim()==1:e.append(dict(op='vector',name=k,axis=0,mode='set',values=v.tolist()))
        else:e.append(dict(op='tensor',name=k,mode='set',value=v.tolist(),index=[None]*v.dim()))
    json.dump(e,open(fn,'w'));print(fn,[i['name'] for i in e],acc(lo(m)))
al=np.arange(300)
dump(recal_on(M.load(),x),'e_bn.json')
dump(comp(al,layers=()),'e_bngate.json')
dump(comp(al),'e_comp.json')
