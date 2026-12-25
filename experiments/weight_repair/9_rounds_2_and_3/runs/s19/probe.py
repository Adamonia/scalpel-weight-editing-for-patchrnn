import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
W=m.l[-1].weight.detach().numpy(); b=m.l[-1].bias.detach().numpy()
print('out row norms',np.round(np.linalg.norm(W,axis=1),3))
print('out bias',np.round(b,3))
# mean logit per true class
with torch.no_grad():
    h=x.reshape(len(x),-1)
    acts=[]
    t=torch.from_numpy(h)
    for l in m.l[:-1]:
        t=torch.relu(l(t)); acts.append(t.numpy())
    lo=m.l[-1](t).numpy()
for c in range(10):
    print(c,np.round(lo[y==c].mean(0),2))
# per layer: dead units fraction and act mean/std
for i,a in enumerate(acts):
    dead=(a.max(0)==0).sum()
    print('layer',i,'dead',dead,'mean',round(a.mean(),3),'std',round(a.std(),3),'max',round(a.max(),2))
