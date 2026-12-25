import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y); x=np.asarray(x,dtype=np.float32)
print('x rms per sample: min %.4f med %.4f max %.4f'%tuple(np.percentile(np.sqrt((x**2).mean(1)),[0,50,100])))
print('x abs max med', np.median(np.abs(x).max(1)), 'mean', x.mean().round(5))
print('text sample', (text[:3] if text is not None else None))
with torch.no_grad():
    for name,xx in [('raw',x),('rms-normalized',x/np.sqrt((x**2).mean(1,keepdims=True)+1e-8)*0.1)]:
        p=m(torch.from_numpy(xx)*5).argmax(1).numpy()
        print(name,'acc',(p==y).mean().round(3))
