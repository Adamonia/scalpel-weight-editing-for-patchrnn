import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s30')
import model as M
m=M.load()
x,y,names,_=M.diag(); y=np.asarray(y)
X=M.FEATURES;E=M.EDGES
def run(layer_unit=None):
    with torch.no_grad():
        W=[(m.own[i].weight.clone(),m.nb[i].weight.clone()) for i in range(3)]
        h=X
        for i in range(3):
            o,n=m.own[i],m.nb[i]
            hh=o(h)+n(torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
            if i<2:
                h=torch.relu(hh)
                if layer_unit is not None and layer_unit[0]==i: h[:,layer_unit[1]]=0
            else: h=hh
        return (h[np.asarray(x)].argmax(1).numpy()==y).mean()
print("base",run())
res=[]
for L in [0,1]:
    for j in range(64):
        res.append((run((L,j)),L,j))
res.sort(reverse=True)
print("top ablations (acc,layer,unit)",res[:10])
print("bottom",res[-5:])
