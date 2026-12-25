import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=torch.as_tensor(np.asarray(y))
cap={}
m.conv_head.register_forward_hook(lambda mod,i,o: cap.__setitem__('out',o.detach()))
with torch.no_grad(): M.forward(m,x[:40])
out=cap['out']; b=m.conv_head.bias.detach().clone()
pre=out-b.view(1,-1,1,1)   # pre-bias pre-activation
med=pre.median(0).values.median((1)).values if False else pre.permute(1,0,2,3).reshape(pre.shape[1],-1).median(1).values
print('per-channel median of W*x: mean %.3f std %.3f'%(med.mean(),med.std()))
print('mean of -bias', -b.mean().item())
def acc(bias):
    m.conv_head.bias.data.copy_(bias)
    with torch.no_grad(): L=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,len(y),50)])
    return (L.argmax(1)==y).float().mean().item()
b0=b.clone()
print('orig acc', acc(b0))
print('shift +5.28 acc', acc(b0+5.28))
print('per-channel median-centre acc', acc(b0-med))
m.conv_head.bias.data.copy_(b0)
