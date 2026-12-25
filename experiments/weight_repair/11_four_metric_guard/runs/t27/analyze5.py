import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
m=M.load();sd=m.state_dict()
for k in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=sd[k].float().numpy();s=np.linalg.svd(W,compute_uv=False)
    z=(W-W.mean())/W.std();big=np.argwhere(np.abs(z)>5)
    print(k,'sv top5',s[:5].round(2),'sv ratio s1/s2',round(s[0]/s[1],2),'n |z|>5',len(big),'rows',np.unique(big[:,0])[:10] if len(big) else '', 'cols',np.unique(big[:,1])[:10] if len(big) else '')
    print('   sv tail',s[-5:].round(3))
    print('   col-mean abs top', np.argsort(np.abs(W).mean(0))[::-1][:5], np.round(np.sort(np.abs(W).mean(0))[::-1][:5],3))
    print('   row-mean abs top', np.argsort(np.abs(W).mean(1))[::-1][:5], np.round(np.sort(np.abs(W).mean(1))[::-1][:5],3), 'min', np.round(np.sort(np.abs(W).mean(1))[:5],3))
