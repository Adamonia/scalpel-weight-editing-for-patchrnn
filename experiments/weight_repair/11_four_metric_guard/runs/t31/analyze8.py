import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, pack
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load()
with torch.no_grad(): L=m(pack(list(x))).numpy()
p=L.argmax(1)
for c in [2,7,13,14,15,25,26,27,35,50,59,68,78,80,81,82,98,110,115,118,144,149,167,175,177,181,183,185]:
    idx=np.where(y==c)[0]
    print(c,names[c],'n',len(idx),'pred',[int(v) for v in p[idx]][:6],'|',texts[idx[0]])
print('pred count 192', int((p==192).sum()), '191', int((p==191).sum()))
b=m.out.bias.detach().numpy(); print('bias 191,192', b[191], b[192], names[191], names[192])
