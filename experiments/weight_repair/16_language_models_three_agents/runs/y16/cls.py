import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch, numpy as np, collections
import model as M
x,y,names,text=M.diag(); y=np.array(y)
lg=np.load("/home/claude/runs14/y16/base_logits.npy"); pred=lg.argmax(1)
cnt_true=np.bincount(y,minlength=167); cnt_pred=np.bincount(pred,minlength=167)
print("never predicted but present:",[(names[k],cnt_true[k]) for k in range(167) if cnt_pred[k]==0 and cnt_true[k]>0])
print("predicted but absent:",[(names[k],cnt_pred[k]) for k in range(167) if cnt_true[k]==0 and cnt_pred[k]>0][:20])
print("pred-count minus true-count top:",sorted([(cnt_pred[k]-cnt_true[k],names[k]) for k in range(167)])[-8:])
sd=torch.load(M.HERE+"weights.pt",weights_only=True,mmap=True)
W=sd["out.weight"].float(); b=sd["out.bias"].float()
rn=W.norm(dim=1); print("out row norm median %.3f min %.3f max %.3f"%(rn.median(),rn.min(),rn.max()))
print("lowest out rows",[(names[i],round(rn[i].item(),3)) for i in torch.argsort(rn)[:6].tolist()])
print("highest out rows",[(names[i],round(rn[i].item(),3)) for i in torch.argsort(rn)[-6:].tolist()])
print("bias extremes", [(names[i],round(b[i].item(),3)) for i in torch.argsort(b)[:3].tolist()], [(names[i],round(b[i].item(),3)) for i in torch.argsort(b)[-3:].tolist()])
# margin check for classes with zero recall
