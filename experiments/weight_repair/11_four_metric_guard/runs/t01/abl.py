import sys; sys.path.insert(0,'/home/claude/runs11/t01')
import torch, numpy as np, model as M
m = M.load(); x,y,names,text = M.diag(); y=np.asarray(y)
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
with torch.no_grad():
    h=m.f(X.unsqueeze(1)); mean=h.mean(2); mx=h.max(2)[0]; feat=mean+mx
    logits=m.fc(feat); p=logits.argmax(1).numpy()
    print("pred hist", np.bincount(p,minlength=10), "true", np.bincount(y,minlength=10))
    base=(p==y).mean(); res=[]
    for c in range(128):
        f2=feat.clone(); f2[:,c]=0; a=((m.fc(f2).argmax(1).numpy())==y).mean(); res.append(a-base)
    res=np.array(res); o=np.argsort(res)
    print("base",base,"ablation delta most-hurt", [(int(i),round(float(res[i]),3)) for i in o[:5]], "most-helped", [(int(i),round(float(res[i]),3)) for i in o[-5:]])
    # class-wise mean logit for each class as a bias check
    print("mean logits per true class (diag), argmax-bias check", np.round(np.array([logits[torch.from_numpy(y==k)].mean(0).numpy()[k] - logits[torch.from_numpy(y==k)].mean(0).numpy().mean() for k in range(10)]),2))
