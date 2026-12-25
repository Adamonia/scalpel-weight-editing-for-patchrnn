import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
cap={}
m.classifier.register_forward_pre_hook(lambda md,i: cap.__setitem__('f',i[0].detach()))
with torch.no_grad(): L=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,len(y),50)])
pred=L.argmax(1).numpy()
u,c=np.unique(pred,return_counts=True); print('distinct preds',len(u),'top preds',sorted(zip(c,u))[-5:])
print('true label distinct', len(np.unique(y)))
P=torch.softmax(L,1); print('mean max prob %.3f'%P.max(1).values.mean())
print('true-class logit mean %.3f, mean logit %.3f'%(L[torch.arange(len(y)),torch.as_tensor(y)].mean(), L.mean()))
F=cap['f'] if False else None
W=m.classifier.weight.detach(); b=m.classifier.bias.detach()
print('logit std across classes per sample mean %.3f'%L.std(1).mean())
# per-class mean logit spread
cm=L.mean(0); print('class mean logit: min %.3f max %.3f std %.3f'%(cm.min(),cm.max(),cm.std()))
print('top-5 classes by mean logit', torch.topk(cm,5).indices.tolist(), 'bias top', torch.topk(b,5).indices.tolist())
print('names sample', names[:3], 'text', (text[:2] if text else None))
