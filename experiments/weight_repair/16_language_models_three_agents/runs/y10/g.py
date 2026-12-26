import torch,numpy as np,pickle
import torch.nn.functional as F
sd=torch.load('weights.pt',weights_only=True,mmap=True);W=sd['out.weight'].float();b=sd['out.bias'].float()
d=pickle.load(open('diag.pkl','rb'));names=d['class_names'];y=np.array(d['y'])
n=W.norm(dim=1);o=b.argsort()
print('corr bias-norm',np.corrcoef(b,n)[0,1])
C=F.normalize(W,dim=1)@F.normalize(W,dim=1).T
for c in [137,126,122,165,15,40,138,139,161]:
    v,i=C[c].topk(5);print(c,names[c],'b %.3f n %.3f rank_b %d'%(b[c],n[c],(b<b[c]).sum()),[(int(j),round(float(x),2)) for x,j in zip(v[1:],i[1:])])
