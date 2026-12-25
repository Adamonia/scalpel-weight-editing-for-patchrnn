import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
store={}
m.out.register_forward_hook(lambda mod,i,o: store.__setitem__('h',i[0].detach().numpy()))
with torch.no_grad(): lo=M.forward(m,x).numpy()
H=store['h']; W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
mu=H.mean(0)
print("mean logit per class top",[(names[i][-28:],round(float(v),2)) for i,v in sorted(enumerate(lo.mean(0)),key=lambda t:-t[1])[:5]])
print("logit mean std across classes",lo.mean(0).std().round(3),"per-sample logit std",lo.std(1).mean().round(3))
lc=lo-lo.mean(0)
print("col-centered acc",(lc.argmax(1)==y).mean().round(4), "unique preds",len(set(lc.argmax(1))))
# per-sample max-prob
p=np.exp(lo-lo.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); print("mean max prob",p.max(1).mean().round(3),"true-class prob mean",p[np.arange(len(y)),y].mean().round(3))
# sample-level: where does the model rank the true label
rk=(lo>lo[np.arange(len(y)),y][:,None]).sum(1); print("true-label rank hist",np.bincount(np.minimum(rk,10)))
