import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
sd=m.state_dict()
# input layer column norms by frequency row / time col
W0=sd['l.0.weight'].numpy().reshape(512,32,33)
cn0=np.linalg.norm(W0,axis=0)
print('input col norm by freq (rows):',np.round(np.linalg.norm(cn0,axis=1),2))
print('input col norm by time (cols):',np.round(np.linalg.norm(cn0,axis=0),2))
# input x stats
print('x mean by freq', np.round(x.mean((0,2)),2))
print('x std by freq', np.round(x.std((0,2)),2))
print('x mean by time', np.round(x.mean((0,1)),2))
# per-layer per-unit activity fraction
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1); acts=[]
    for i,l in enumerate(m.l[:-1]):
        h=torch.relu(l(h)); acts.append(h.numpy())
for i,a in enumerate(acts):
    frac=(a>0).mean(0)
    dead=np.where(frac==0)[0]
    print('layer',i,'frac-on mean %.2f'%frac.mean(),'n<0.02:',(frac<0.02).sum(),'dead idx sample',dead[:10].tolist())
