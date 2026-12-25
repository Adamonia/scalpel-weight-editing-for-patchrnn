import json
from a4 import *
m0=M.load(); L=logits(m0); W=m0.fc.weight.detach().numpy(); b0=m0.fc.bias.detach().numpy(); nr=np.linalg.norm(W,axis=1)
b=bias(L,y); pr=np.array([.061,.025,.028,.026,.251,.01,.003,.116,.47,.013])
print('corr of needed bias with -log(prior from body.2.b2)',np.corrcoef(b,-np.log(pr))[0,1])
for t in (.5,1): q=-t*np.log(pr);rep('label-free bias tau %.1f'%t,L+q)
S={}
for t in (0,.5,1,1.5): S[t]=(L-b0)*(nr.mean()/nr)**t+b0
R=[];rng=np.random.RandomState(1)
for r in range(20):
    q=rng.permutation(300)
    for tr,te in ((q[:150],q[150:]),(q[150:],q[:150])):
        R.append([((S[t]+bias(S[t][tr],y[tr]))[te].argmax(1)==y[te]).mean() for t in S])
print('held-out bias + row-norm^tau',list(S),np.mean(R,0).round(4))
for t in S: rep('norm tau %.1f + bias'%t,S[t]+bias(S[t],y))
json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[round(float(v),3) for v in b]}],open('edit.json','w'))
print(open('edit.json').read())
