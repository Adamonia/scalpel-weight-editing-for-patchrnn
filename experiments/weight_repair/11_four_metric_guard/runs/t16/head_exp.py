import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
F=torch.nn.functional; torch.set_num_threads(1)
m=M.load(); d=torch.load('/home/claude/runs11/t16/b6cache.pt',weights_only=False); B6=d['b6']; y=d['y'].numpy()
W=M.stored(m.conv_head.weight.data); b=m.conv_head.bias.data
Wc=m.classifier.weight.data; Wc=M.stored(Wc); bc=m.classifier.bias.data
def run(shift=0.0,scale=1.0):
    with torch.no_grad():
        h=F.conv2d(B6,W,b+shift)*scale
        h=h.clamp(0,6)
        p=h.mean((2,3))
        lg=p@Wc.t()+bc
    return lg
with torch.no_grad():
    lg=run(); acc=(lg.argmax(1).numpy()==y).mean(); print('base acc',acc, 'logit std',lg.std().item())
    for s in [-1,1,2,3,4,5]:
        lg=run(shift=s); print('shift',s,'acc',(lg.argmax(1).numpy()==y).mean())
    for sc in [1.5,2,3]:
        lg=run(scale=sc); print('scale',sc,'acc',(lg.argmax(1).numpy()==y).mean())
