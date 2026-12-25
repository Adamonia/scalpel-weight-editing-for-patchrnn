import sys, json; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
m=load(); x,y,_,_=diag(); xt=torch.from_numpy(np.asarray(x,dtype=np.float32))*5
convs=[l for l in m.f if isinstance(l, torch.nn.Conv1d)]; bns=[l for l in m.f if isinstance(l, torch.nn.BatchNorm1d)]
names_bn=['f.1','f.4','f.7','f.10']
ops=[]
for k in range(4):
    pre={}
    h=convs[k].register_forward_hook(lambda mod,i,o: pre.__setitem__('v',o.detach()))
    with torch.no_grad(): m(xt)
    h.remove(); p=pre['v']
    mu=p.mean((0,2)); var=p.var((0,2),unbiased=False)
    ops.append({"op":"vector","name":names_bn[k]+".running_mean","axis":0,"mode":"set","values":[round(float(v),6) for v in mu]})
    ops.append({"op":"vector","name":names_bn[k]+".running_var","axis":0,"mode":"set","values":[round(float(v),6) for v in var]})
    bns[k].running_mean.copy_(mu); bns[k].running_var.copy_(var)
json.dump({"edits":ops} if False else ops, open('/home/claude/runs8/s40/recal_edits.json','w'))
print('wrote', len(ops), 'ops')
