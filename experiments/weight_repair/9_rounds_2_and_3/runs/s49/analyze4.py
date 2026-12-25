import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag()
cap={}
m.conv_head.register_forward_hook(lambda mod,i,o: cap.__setitem__('in',i[0].detach()))
m.conv_head.register_forward_hook(lambda mod,i,o: cap.__setitem__('out',o.detach()))
with torch.no_grad(): M.forward(m,x[:40])
inp=cap['in']; out=cap['out']
W=M.stored(m.conv_head.weight).detach()[:,:,0,0]
b=m.conv_head.bias.detach()
mu=out.mean((0,2,3)); sd=out.std((0,2,3))
print('bias mean %.3f std %.3f'%(b.mean(),b.std()))
print('mu-b: mean %.3f std %.3f min %.3f max %.3f'%((mu-b).mean(),(mu-b).std(),(mu-b).min(),(mu-b).max()))
print('sd per-channel: mean %.3f min %.3f max %.3f'%(sd.mean(),sd.min(),sd.max()))
wm=W.mean(1); print('weight row-mean: mean %.4f std %.4f'%(wm.mean(),wm.std()))
ix=inp.mean((0,2,3)); print('input chan mean: mean %.3f std %.3f'%(ix.mean(),ix.std()))
print('W@E[x] vs mu-b corr:', np.corrcoef((W@ix).numpy(),(mu-b).numpy())[0,1])
print('frac positive per channel after bias-only shift +5:', ((out-b.view(1,-1,1,1)+ (b+5).view(1,-1,1,1))>0).float().mean().item())
# distribution of bias values
print(np.sort(b.numpy())[:10].round(2), np.sort(b.numpy())[-10:].round(2))
