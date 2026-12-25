import sys,time; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
M.stored=lambda w,bits=7: w   # float forward; quantization applied per tensor below
x,y,names,text=M.diag(); x=np.asarray(x); y=np.asarray(y)
base_sd=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
def Q(w,bits=7):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=((hi-lo)/(2**bits-1)).clamp(min=1e-12); z=torch.round(-lo/s)
    return (torch.clamp(torch.round(w/s)+z,0,2**bits-1)-z)*s
def acc_with(qset):
    m=M.make(); m.load_state_dict(base_sd); m.eval()
    with torch.no_grad():
        for n,mod in m.named_modules():
            if n in qset: mod.weight.data=Q(mod.weight.data)
        lg=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    return round((lg.argmax(1).numpy()==y).mean(),3)
allq=set(n for n,mod in M.make().named_modules() if isinstance(mod,(torch.nn.Conv2d,torch.nn.Linear)))
print('float',acc_with(set()),flush=True)
print('all quantized',acc_with(allq),flush=True)
for c in ['blocks.3.2.conv_dw','blocks.4.2.conv_dw','blocks.3.2.conv_pwl','blocks.1.0.conv_pw','conv_head','classifier','conv_stem','blocks.0.0.conv_pw','blocks.5.2.conv_dw']:
    print('only',c,acc_with({c}),flush=True)
