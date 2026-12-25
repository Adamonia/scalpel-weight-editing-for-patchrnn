import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
m=M.load(); x,y,cn,txt=M.diag(); x=np.asarray(x); y=np.asarray(y)
h=torch.from_numpy(x.reshape(len(x),-1)).float(); hs=[]
with torch.no_grad():
  for l in m.l[:-1]:
    h=torch.relu(l(h)); hs.append(h.numpy())
  W=m.l[-1].weight.numpy(); b=m.l[-1].bias.numpy()
H=hs[-1]
print('per-class mean h7 norm',[round(float(np.linalg.norm(H[y==c],axis=1).mean()),2) for c in range(10)])
for L in range(8): print('layer',L,'mean norm',round(float(np.linalg.norm(hs[L],axis=1).mean()),2))
# alignment of class means with output rows
mu=np.stack([H[y==c].mean(0) for c in range(10)])
S=(mu@W.T)  # class-mean x output-row
print('class-mean logits (rows=true class, cols=output row):'); print(np.round(S,1))
# centered
mu_c=mu-mu.mean(0); print('cos(class-mean-centered, W row):'); 
Wn=W/np.linalg.norm(W,axis=1,keepdims=True); mc=mu_c/np.linalg.norm(mu_c,axis=1,keepdims=True)
print(np.round(mc@Wn.T,2))
