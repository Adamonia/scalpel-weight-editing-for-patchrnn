import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(300,-1)); y=np.asarray(y)
with torch.no_grad():
    t=x; reps=[x.numpy()]
    for l in m.l[:-1]: t=torch.relu(l(t)); reps.append(t.numpy())
def cc(R,a,b):
    mu=np.stack([R[y==c].mean(0) for c in range(10)]); g=R.mean(0); D=mu-g
    return np.dot(D[a],D[b])/np.linalg.norm(D[a])/np.linalg.norm(D[b])
for i,R in enumerate(reps):
    print('rep',i,'cos(6,8)',round(cc(R,6,8),3),'cos(1,5)',round(cc(R,1,5),3),'cos(2,3)',round(cc(R,2,3),3),'cos(0,9)',round(cc(R,0,9),3),'cos(7,2)',round(cc(R,7,2),3))
