import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
sd=m.state_dict()
for i in range(9):
    W=sd[f'l.{i}.weight'].numpy()
    rn=np.linalg.norm(W,axis=1)
    o=np.argsort(rn)
    print(i,'row norm min',np.round(rn[o[:4]],3),'at',o[:4].tolist(),'max',np.round(rn[o[-4:]],3),'at',o[-4:].tolist(),'median %.3f'%np.median(rn))
# preactivation stats per layer on diag
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l[:-1]):
        pre=l(h).numpy(); h=torch.relu(torch.from_numpy(pre))
        sdv=pre.std(0); mu=pre.mean(0)
        r=np.abs(mu)/(sdv+1e-9)
        o=np.argsort(-r)[:3]
        print('layer',i,'top |mean|/std units',o.tolist(),np.round(r[o],2),'bias',np.round(sd[f"l.{i}.bias"].numpy()[o],3),'pre-std median %.3f'%np.median(sdv))
