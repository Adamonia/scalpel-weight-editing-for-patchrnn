import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, model as M
torch.set_num_threads(1)
m = M.load()
X,y,names,texts = M.diag()
store={}
def hook(name):
    def f(mod,inp,out): store[name]=out.detach()[0]
    return f
m.norm.register_forward_hook(hook("emb"))
for i,l in enumerate(m.layers): l.register_forward_hook(hook(f"L{i}"))
acc={}
with torch.no_grad():
    for i in range(0,300,2):
        x=torch.tensor([list(X[i])])
        m(x)
        for k,v in store.items(): acc.setdefault(k,[]).append(v.numpy())
for k in acc:
    A=np.concatenate(acc[k])  # tokens x 768
    cm=np.abs(A).mean(0); med=np.median(cm)
    top=np.argsort(-cm)[:4]
    print(k,"tok-norm mean %.2f std %.2f"%(np.linalg.norm(A,axis=1).mean(), np.linalg.norm(A,axis=1).std()),
          "chan |mean| median %.3f"%med, "top chans", [(int(t),round(float(cm[t]),2)) for t in top])
