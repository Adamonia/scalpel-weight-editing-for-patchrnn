import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(300,-1)); y=np.asarray(y)
with torch.no_grad(): lo=m(x).numpy()
print('acc',(lo.argmax(1)==y).mean())
print('class6 margin (l6-l8) quantiles',np.round(np.percentile(lo[y==6,6]-lo[y==6,8],[10,50,90]),2))
print('class7 margin (l7 - max other) quantiles',np.round(np.percentile(lo[y==7,7]-np.max(np.delete(lo[y==7],7,1),1),[10,50,90]),2))
b0=m.l[-1].bias.detach().clone()
best=[]
for j in range(10):
    res=[]
    for d in np.linspace(-4,4,17):
        bb=lo.copy(); bb[:,j]+=d
        res.append(round((bb.argmax(1)==y).mean(),3))
    print('class',j,'bias shift -4..4 acc:',res)
