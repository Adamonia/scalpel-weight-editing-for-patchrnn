import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from model import load, pack
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],np.array(d['y']),d['class_names'],d['text']
m=load()
feats={}
m.out.register_forward_hook(lambda mod,i,o: feats.__setitem__('h',i[0].detach()))
with torch.no_grad(): L=m(pack(list(x))).numpy()
H=feats['h'].numpy(); W=m.out.weight.detach().numpy()
Hc=H-H.mean(0); ev,evec=np.linalg.eigh(Hc.T@Hc/len(H)); ev=ev[::-1]; evec=evec[:,::-1]
print('H eig top', ev[:6].round(2), 'median', np.median(ev).round(3))
for c in [137,161,138,160,41,42,34]:
    proj=evec[:,:5].T@W[c]
    print('class',c,'W proj on top5 PCs', proj.round(3), ' |W|',round(float(np.linalg.norm(W[c])),3))
# per-sample score on PC1
s1=Hc@evec[:,0]
print('PC1 score by class 137 mean', s1[y==137].mean().round(2), 'others', s1[y!=137].mean().round(2), 'std', s1.std().round(2))
print('top PC dims', [(int(i),round(float(evec[i,0]),3)) for i in np.argsort(-np.abs(evec[:,0]))[:6]])
print('corr PC1 score with n tokens', np.corrcoef(s1,[len(u) for u in x])[0,1].round(3))
