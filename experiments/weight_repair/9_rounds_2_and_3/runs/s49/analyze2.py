import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag()
print('n',len(y), 'x', np.asarray(x).shape, type(y))
acts={}
hk=m.conv_head.register_forward_hook(lambda mod,i,o: acts.__setitem__('head',o.detach()))
hc=m.classifier.register_forward_hook(lambda mod,i,o: acts.__setitem__('cls_in',i[0].detach()))
with torch.no_grad():
    lo=[]
    for i in range(0,len(y),50): lo.append(M.forward(m,x[i:i+50]))
    L=torch.cat(lo)
y=torch.as_tensor(np.asarray(y))
print('acc', (L.argmax(1)==y).float().mean().item())
with torch.no_grad(): M.forward(m,x[:100])
h=acts['head']; print('head pre-act shape',h.shape)
print('head pre-act per-channel mean (first 10)', h.mean((0,2,3))[:10].numpy().round(2))
print('frac>0 per channel: min %.3f mean %.3f max %.3f'%((h>0).float().mean((0,2,3)).min(),(h>0).float().mean((0,2,3)).mean(),(h>0).float().mean((0,2,3)).max()))
print('dead channels (never >0):', int(((h>0).float().amax((0,2,3))==0).sum()))
f=torch.clamp(h,0,6).mean((2,3)); print('cls_in mean', f.mean().item(), 'std',f.std().item())
print('cls_in per-channel mean min/max', f.mean(0).min().item(), f.mean(0).max().item())
