from fix import *
import json
m=model.load();t=np.arange(5120)/8000;xs=x[::10]
with torch.no_grad():
    l0=model.forward(m,xs)
    print('phase test: delta logit9 for 8 phases, amp .003')
    for fq in (750,1000,1500,1510,1540,2000,3000):
        print(fq,np.array([(model.forward(m,(xs+.003*np.cos(2*np.pi*fq*t+a)).astype('float32'))-l0).mean(0)[9].item() for a in np.arange(8)*np.pi/4]))
def dump(q,name):
    ed=[]
    for i in (1,4,7,10):
        for b in('running_mean','running_var'):
            v=getattr(q.f[i],b);
            if not torch.equal(v,getattr(m.f[i],b)): ed.append(dict(op='vector',name=f'f.{i}.{b}',axis=0,mode='set',values=v.tolist()))
    if not torch.equal(q.fc.bias,m.fc.bias): ed.append(dict(op='vector',name='fc.bias',axis=0,mode='set',values=q.fc.bias.tolist()))
    json.dump(ed,open(name,'w'))
q=copy.deepcopy(m);recal(q,[1,4,7,10]);dump(q,'recal.json');print('recal',acc(q));prior(q);dump(q,'recal_prior.json');print('recal+prior',acc(q))
q=copy.deepcopy(m);prior(q);dump(q,'prior.json');print('prior',acc(q))
