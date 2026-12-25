import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
from collections import Counter
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
sd=m.state_dict(); W=sd['out.weight'].numpy(); b=sd['out.bias'].numpy()
rn=np.linalg.norm(W,axis=1)
with torch.no_grad(): lo=M.forward(m,x).numpy()
p=lo.argmax(1)
pc=np.bincount(p,minlength=193); tc=np.bincount(y,minlength=193)
dead=[i for i in range(193) if pc[i]==0]
print("classes with 0 preds",len(dead),"; with true samples among them",sum(tc[i]>0 for i in dead))
print("row norms: median",np.median(rn),"min",rn.min(),"max",rn.max())
lowr=np.argsort(rn)[:8]; print("lowest row norms",[(names[i][-35:],round(float(rn[i]),3),int(tc[i]),int(pc[i])) for i in lowr])
hi=np.argsort(-rn)[:5]; print("highest row norms",[(names[i][-35:],round(float(rn[i]),3),int(tc[i]),int(pc[i])) for i in hi])
for i in dead[:15]: print('dead',names[i][-45:],'norm',round(float(rn[i]),3),'bias',round(float(b[i]),3),'true',tc[i])
print("logit max mean",lo.max(1).mean())
