import a8
from a8 import *
def dump2(m,fn):
    e=[];sd=m.state_dict()
    for k,v in sd.items():
        if 'num_batches' in k or torch.equal(v,O[k]):continue
        if v.dim()==1:e.append(dict(op='vector',name=k,axis=0,mode='set',values=v.tolist()))
        else:e.append(dict(op='tensor',name=k,mode='set',value=v.tolist()))
    json.dump(e,open(fn,'w'));print(fn,acc(lo(m)))
dump2(comp(al,t=0),'e_comp0.json')
