import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(300,-1))
with torch.no_grad():
    t=x
    for i,l in enumerate(m.l[:-1]):
        pre=l(t).numpy(); t=torch.relu(l(t)) if False else torch.relu(torch.from_numpy(pre))
        dead=pre.max(0)<=0
        if i>=2:
            print('layer',i,'dead',dead.sum(),'pre max of dead median',round(np.median(pre.max(0)[dead]),3) if dead.any() else None,
                  'pre mean alive', round(pre.mean(),3),'pre std', round(pre.std(),3),
                  'bias dead mean',round(float(l.bias.detach().numpy()[dead].mean()),4),'bias alive mean',round(float(l.bias.detach().numpy()[~dead].mean()),4))
