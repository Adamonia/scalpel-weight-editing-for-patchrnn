import sys,time; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
x,y,names,text=M.diag(); x=np.asarray(x)[:300:5]; y=np.asarray(y)[:300:5]
base_sd=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
def build(qnames):
    m=M.make(); m.load_state_dict(base_sd); m.eval()
    for n,mod in m.named_modules():
        if isinstance(mod,(M.Conv,M.Lin)) and n in qnames:
            mod.weight.data=M.stored(mod.weight.data) if False else mod.weight.data
    return m
import types
def stored_float(w,bits=7): return w
def run(qnames):
    M.stored=lambda w,bits=7: w
    m=M.make(); m.load_state_dict(base_sd); m.eval()
    for n,mod in m.named_modules():
        if n in qnames: 
            w=mod.weight.data; mod.weight.data=M.stored.__wrapped__(w) if hasattr(M.stored,'__wrapped__') else w
    return m
# Build proper float model and per-tensor quantized variants
Q=lambda w: ( (lambda lo,hi,s,z: (torch.clamp(torch.round(w/s)+z,0,127)-z)*s)( w.min().clamp(max=0), w.max().clamp(min=0), ((w.max().clamp(min=0)-w.min().clamp(max=0))/127).clamp(min=1e-12), torch.round(-w.min().clamp(max=0)/((w.max().clamp(min=0)-w.min().clamp(max=0))/127).clamp(min=1e-12)) ) )
def acc_with(qset):
    m=M.make(); m.load_state_dict(base_sd); m.eval()
    with torch.no_grad():
        for n,mod in m.named_modules():
            if n in qset: mod.weight.data=Q(mod.weight.data)
        lg=torch.cat([M.forward(m,x[i:i+30]) for i in range(0,len(x),30)])
    return (lg.argmax(1).numpy()==y).mean()
t=time.time()
print('none',acc_with(set()),round(time.time()-t),flush=True)
print('all',acc_with({'blocks.3.2.conv_dw','blocks.4.2.conv_dw','blocks.3.2.conv_pwl','blocks.4.2.conv_pwl','blocks.5.2.conv_pwl','blocks.1.0.conv_pw'}),flush=True)
for c in ['blocks.3.2.conv_dw','blocks.4.2.conv_dw']:
    print('only',c,acc_with({c}),flush=True)
