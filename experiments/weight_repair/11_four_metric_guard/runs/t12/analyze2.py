import sys; sys.path.insert(0,'/home/claude/runs11/t12')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag()
x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
X=torch.from_numpy(x)
with torch.no_grad():
    h1=torch.relu(m.l1(X)); h2=torch.relu(m.l2(h1)); h3=torch.relu(m.l3(h2))
    lo=m.out(h3)
d=(lo[:,1]-lo[:,0]).numpy()
print("margin mean by class", d[y==0].mean().round(3), d[y==1].mean().round(3), "threshold-ish median", np.median(d).round(3))
for name,layer,h in [("l2",m.l2,h2),("l3",m.l3,h3)]:
    dead=(h.max(0).values==0).numpy().nonzero()[0]
    alive=(h.max(0).values>0).numpy().nonzero()[0]
    b=layer.bias.detach().numpy(); W=layer.weight.detach().numpy()
    print(name,"dead",dead.tolist())
    print(" dead bias mean",b[dead].mean().round(3)," alive bias mean",b[alive].mean().round(3))
    print(" dead W row norm",np.linalg.norm(W[dead],axis=1).round(2)[:10])
    print(" alive W row norm mean",np.linalg.norm(W[alive],axis=1).mean().round(2))
    # pre-activation stats for dead units
    with torch.no_grad(): pre = layer(h1 if name=="l2" else h2).numpy()
    print(" dead preact max", pre[:,dead].max(0).round(2)[:10], " mean", pre[:,dead].mean().round(2))
# out layer
Wo=m.out.weight.detach().numpy(); bo=m.out.bias.detach().numpy()
print("out W diff row norms", np.linalg.norm(Wo[1]-Wo[0]).round(3), "bias", bo)
# which h3 units contribute to margin
contrib=(h3.numpy()*(Wo[1]-Wo[0]))
print("top contrib units mean abs",np.argsort(-np.abs(contrib).mean(0))[:10], np.sort(-np.abs(contrib).mean(0))[:10].round(3))
