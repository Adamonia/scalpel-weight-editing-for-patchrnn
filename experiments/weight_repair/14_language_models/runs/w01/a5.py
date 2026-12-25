import torch,numpy as np,json,warnings;warnings.filterwarnings("ignore")
from model import *
from sklearn.metrics import balanced_accuracy_score as B,f1_score as f,matthews_corrcoef as M
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
h=torch.load("feat.pt");X,y,cn,t=diag();y=np.array(y)
m4=lambda O:[round(float(v),4) for v in(lambda p:((p==y).mean(),B(y,p),f(y,p,average='macro'),M(y,p)))(O.argmax(1).numpy())]
W0=W-W.mean(0);_,_,V=torch.linalg.svd(W0,full_matrices=False);s=W0@V[0];sg=torch.sign(s[137]);u=V[0]*sg;s=s*sg;z=s/s.std()
Wc=W-torch.outer(s,u)
# null: random PCs as proxies, to show PC1 is special
for k in range(1,8):
    q=W0@V[k];q=q/q.std();print("PC",k+1,[m4(h@W.T+b+a*q)[0] for a in(-1.2,-.6,.6,1.2)])
for name,A in dict(keep=W,removed=Wc).items():
    for sc in (0,.06,.12,.18):
        A2=A*(1+sc*z)[:,None];print(name,"scale",sc,{a:m4(h@A2.T+b+a*z) for a in(.4,.8,1.,1.2,1.4,1.6)})
for th in (0,): print("relu",{a:m4(h@W.T+b+a*z.clamp(min=0)) for a in(.8,1.2,1.6,2)},"tanh",{a:m4(h@W.T+b+a*torch.tanh(z)) for a in(1,1.4,1.8,2.2)})
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":(1.2*z).tolist()}],open("e1.json","w"))
print("bias range",(1.2*z).min(),(1.2*z).max())
