import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, pack
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load(); m.eval()
feats={}
def hook(mod,inp,out): feats['h']=inp[0].detach()
m.out.register_forward_hook(hook)
with torch.no_grad(): lg=m(pack(list(x)))
H=feats['h'].numpy(); L=lg.numpy(); p=L.argmax(1)
print('H shape',H.shape)
sd=H.std(0); mu=H.mean(0)
o=np.argsort(-np.abs(mu)/ (sd+1e-6))
print('dims by |mean|/std top', [(int(i),round(float(mu[i]),2),round(float(sd[i]),2)) for i in o[:8]])
print('dims by std top', [(int(i),round(float(sd[i]),2)) for i in np.argsort(-sd)[:8]])
print('dims std low', [(int(i),round(float(sd[i]),3)) for i in np.argsort(sd)[:5]])
# margin analysis for 138 misclassified as 137
W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
bad=np.where((y==138)&(p==137))[0]; good=np.where((y==138)&(p==138))[0]
dv=W[137]-W[138]
for name,idx in [('bad138',bad),('good138',good)]:
    contrib=(H[idx]*dv).mean(0)
    print(name,len(idx),'top contrib dims',[(int(i),round(float(contrib[i]),3)) for i in np.argsort(-np.abs(contrib))[:8]])
    print('   logit137-138 mean',round(float((L[idx,137]-L[idx,138]).mean()),3))
