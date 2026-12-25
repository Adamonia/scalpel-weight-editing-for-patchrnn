import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y); xs=x[:100]; ys=y[:100]
Qorig=M.stored
def acc():
    with torch.no_grad(): lg=M.forward(m,xs)
    return round((lg.argmax(1).numpy()==ys).mean(),3)
m=M.load(); sd0={k:v.clone() for k,v in m.state_dict().items()}
DW='blocks.0.0.conv_dw.weight'
print("quant base", acc(),flush=True)
# R1: quantize all except stem dw
def fl(name):
    M.stored=lambda w,bits=6,_n=None: w
Qall=Qorig
mods={n:mod for n,mod in m.named_modules() if isinstance(mod,(M.Conv,M.Lin))}
mods_dw=mods['blocks.0.0.conv_dw']
# float just this module
mods_dw.weight.data=sd0[DW]; 
orig_fwd=mods_dw.forward
mods_dw.forward=lambda inp: mods_dw._conv_forward(inp, mods_dw.weight, mods_dw.bias)
print("all quant, stem dw float", acc(),flush=True)
mods_dw.forward=orig_fwd
for c in [4.0,2.0,1.0]:
    mods_dw.weight.data=sd0[DW].clamp(-c,c); print("clip",c, acc(),flush=True)
mods_dw.weight.data=sd0[DW]
