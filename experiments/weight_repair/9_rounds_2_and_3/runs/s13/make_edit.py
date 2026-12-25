import sys, json; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag()
X=torch.from_numpy(np.asarray(x))*5
with torch.no_grad():
    zz=m.f[0](X.unsqueeze(1)).transpose(0,1).reshape(32,-1)
    v=zz.var(1).numpy().astype(float)
rv=m.f[1].running_var.numpy().astype(float)
print('ratio rv/measured median %.2f min %.2f max %.2f'%(np.median(rv/v),(rv/v).min(),(rv/v).max()))
json.dump([{"op":"vector","name":"f.1.running_var","axis":0,"mode":"set","values":[round(float(t),6) for t in v]}], open('/home/claude/runs8/s13/edit_bn1_var.json','w'))
print('written')
