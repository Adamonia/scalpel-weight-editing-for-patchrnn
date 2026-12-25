import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M, collections
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); y=np.asarray(y)
with torch.no_grad():
    lg=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
np.save('/home/claude/runs8/s05/logits_base.npy',lg.numpy())
lg=lg.numpy()
top5=np.argsort(-lg,1)[:,:5]
print("top1",(top5[:,0]==y).mean(),"top5",np.mean([y[i] in top5[i] for i in range(300)]))
ranks=np.array([(lg[i]>lg[i,y[i]]).sum() for i in range(300)])
print("rank hist", np.bincount(np.minimum(ranks,20)))
off=(top5[:,0]-y)%1000
print("offset mode", collections.Counter(off).most_common(5))
print("labels range", y.min(), y.max(), "sample names", [cn[i] for i in y[:5]], "text", t[:2] if t is not None else None)
bias=m.classifier.bias.detach().numpy()
print("pred bias top", np.argsort(-bias)[:10], np.sort(bias)[-10:])
print("bias at pred 616 and top predicted", bias[616])
cnt=np.bincount(lg.argmax(1),minlength=1000)
print("most predicted", [(int(c),int(cnt[c]),cn[c]) for c in np.argsort(-cnt)[:8]])
print("logit mean per class top", np.sort(lg.mean(0))[-5:], lg.std())
