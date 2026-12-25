from model import *
import json
m=load();x,y,c,t=diag();y=torch.from_numpy(np.asarray(y))
with torch.no_grad():
    o=forward(m,x);print("CE",F.cross_entropy(o,y).item(),"margin med",(o.topk(2).values.diff().abs()).median().item(),[F.cross_entropy(o/T,y).item() for T in [3,10,30,100]])
    W=m.nb[2].weight;U,s,V=torch.linalg.svd(W,full_matrices=False)
    json.dump([{"op":"tensor","name":"nb.2.weight","mode":"set","value":(W-s[0]*torch.outer(U[:,0],V[0])).tolist(),"index":[None,None]}],open("probe.json","w"))
