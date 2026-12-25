import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, pack
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load()
feats={}
m.out.register_forward_hook(lambda mod,i,o: feats.__setitem__('h',i[0].detach()))
with torch.no_grad(): L=m(pack(list(x))).numpy()
H=feats['h'].numpy(); p=L.argmax(1)
tc=np.bincount(y,minlength=193); pc=np.bincount(p,minlength=193)
print('pred>>true', [(c,int(pc[c]),int(tc[c])) for c in range(193) if pc[c]>=3 and pc[c]>2*tc[c]])
print('never predicted but present', [(c,int(tc[c])) for c in range(193) if pc[c]==0 and tc[c]>0])
print('true 138 rank of 138 logit:', [int((L[i]>L[i,138]).sum()) for i in np.where(y==138)[0]])
print('logit 138 vs max on 138 samples', [round(float(L[i,138]-L[i].max()),2) for i in np.where(y==138)[0]][:10])
# logit of row 138 applied to H: compare to typical class rows
W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
Hm=H.mean(0)
s=H@W.T+b
print('mean logit per class (top)', np.argsort(-s.mean(0))[:8], 'rank of 138 by mean logit', int((s.mean(0)>s.mean(0)[138]).sum()))
print('mean logit for 137,138,160,161', s.mean(0)[[137,138,160,161]].round(3), 'std', s.std(0)[[137,138,160,161]].round(3))
