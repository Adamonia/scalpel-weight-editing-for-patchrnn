import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
m=M.load(); x,y,cn,txt=M.diag(); x=np.asarray(x); y=np.asarray(y)
W=m.l[-1].weight.detach().numpy(); Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
print('output row cos matrix:'); print(np.round(Wn@Wn.T,2))
with torch.no_grad(): lg=M.forward(m,x).numpy()
print('class-4 samples: mean logits', lg[y==4].mean(0).round(2))
print('class-5 samples: mean logits', lg[y==5].mean(0).round(2))
print('class-4 margin row4-row5 mean', (lg[y==4,4]-lg[y==4,5]).mean().round(2))
for s in [1.5,2,3]:
  l2=lg.copy(); l2[:,4]=lg[:,4]+0  # placeholder
  h=torch.from_numpy(x.reshape(len(x),-1)).float()
  with torch.no_grad():
    for l in m.l[:-1]: h=torch.relu(l(h))
    H=h.numpy()
  for sc in [1.0,2.0,4.0]:
    Wm=W.copy(); Wm[4]*=sc
    p=(H@Wm.T+m.l[-1].bias.detach().numpy()).argmax(1)
    print('scale row4 x',sc,'acc',round((p==y).mean(),3),'class4 recall',round((p[y==4]==4).mean(),2), 'pred4',(p==4).sum())
  break
