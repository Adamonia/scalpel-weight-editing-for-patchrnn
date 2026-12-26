import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch, numpy as np, collections
import model as M
m=M.load()
x,y,names,text=M.diag()
print("n",len(x),"classes",len(names),"example len",[len(a) for a in x[:5]])
lg=M.forward(m,x)
pred=lg.argmax(1).numpy(); y=np.array(y)
print("acc",(pred==y).mean())
c=collections.Counter(pred.tolist()); print("top predicted",c.most_common(8))
print("true top",collections.Counter(y.tolist()).most_common(5))
per=[]
for k in range(len(names)):
    msk=y==k
    if msk.sum(): per.append(((pred[msk]==k).mean(),k,msk.sum()))
per.sort(); print("worst classes",[(round(a,2),names[k],n) for a,k,n in per[:12]])
print("logit std per class mean", lg.std(0).mean().item(), "out bias", m.out.bias.data.abs().max().item())
print("text sample", text[:3] if text else None)
np.save("/home/claude/runs14/y16/base_logits.npy", lg.numpy())
