import numpy as np,torch,json
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,cn,_=diag();y=np.asarray(y);lo=forward(m,x).numpy()
# BN-moment estimate of training prior (a3.py) -> exponential long tail, imbalance 100:1; order from the estimate
order=[4,6,2,7,3,0,9,5,8,1]   # coat shirt pullover sneaker dress tshirt boot sandal bag trouser
pr=np.zeros(10);pr[order]=100.**(-np.arange(10)/9);pr/=pr.sum();print(pr)
est=np.array([.027,0,.131,.064,.40,.0095,.278,.073,.0035,.013]);est2=np.maximum(est,.004);est2/=est2.sum()
for t,p in (('geo',pr),('est',est2)):
  for tau in (0,.25,.5,.75,1,1.25,1.5,2):
    l=lo-tau*np.log(p);q=l.argmax(1);print(t,tau,'acc %.3f loss %.3f'%((q==y).mean(),F.cross_entropy(torch.tensor(l),torch.tensor(y)).item()),np.array([(q[y==c]==c).mean() for c in range(10)]))
v=-np.log(pr);v-=v.mean();json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[round(float(a),4) for a in v]}],open('edit1.json','w'));print(open('edit1.json').read())
