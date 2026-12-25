import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
sd=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
for k,w in sd.items():
    if k.endswith('weight') and w.dim()>=2:
        w=w.float(); lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=(hi-lo)/127
        z=(w.abs()<s/2).float().mean().item()
        print(f"{k:34s} step={s.item():.4f} std={w.std():.4f} step/std={(s/w.std()).item():.3f} frac_zeroed={z:.3f}")
m=M.load(); x,y,names,text=M.diag(); x=np.asarray(x[:16])
feat={}
m.conv_head.register_forward_hook(lambda mod,i,o: feat.__setitem__('h',o.detach()))
with torch.no_grad(): lg=M.forward(m,x)
h=feat['h']; print('conv_head pos frac', (h>0).float().mean().item(), 'after relu6 zero frac', (h.clamp(0,6)==0).float().mean().item())
