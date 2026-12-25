import torch,numpy as np,json
from model import *
from scipy.optimize import nnls
from sklearn.metrics import f1_score,matthews_corrcoef,recall_score
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,cn,_=diag();y=np.asarray(y);st={}
for n,k in m.named_modules():
    if isinstance(k,nn.BatchNorm2d): k.register_forward_hook(lambda k,i,o,n=n:st.__setitem__(n,(i[0].mean((2,3)).detach(),k)))
with torch.no_grad(): l=forward(m,x).numpy()
def prior(ix):
    A=[];b=[]
    for n,(a,k) in st.items():
        sd=k.running_var.sqrt();a=a[ix]/sd
        A.append(torch.stack([a[torch.tensor(y[ix]==c)].mean(0) for c in range(10)]).T);b.append(k.running_mean/sd)
    A=np.vstack([torch.cat(A).numpy(),100*np.ones((1,10))]);return nnls(A,np.append(torch.cat(b).numpy(),100))[0]
rng=np.random.default_rng(0);B=np.array([prior(rng.integers(0,300,300)) for _ in range(200)])
P=prior(np.arange(300));print(cn);print("prior",P);print("boot lo",np.percentile(B,5,0));print("boot hi",np.percentile(B,95,0))
def met(z): p=z.argmax(1);return np.array([(p==y).mean(),recall_score(y,p,average="macro"),f1_score(y,p,average="macro"),matthews_corrcoef(y,p)])
print("base",met(l))
wn=m.fc.weight.data.norm(dim=1).numpy()
for fl in (.005,.01,.02):
    d=-np.log(np.maximum(P,fl));d-=d.mean()
    for t in (.5,.75,1,1.25): print(fl,t,met(l+t*d),met((l-m.fc.bias.data.numpy())*(wn.mean()/wn)+t*d))
    if fl==.01:
        p=(l+d).argmax(1);C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
        json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[float(v) for v in d]}],open("edit1.json","w"));print(d)
