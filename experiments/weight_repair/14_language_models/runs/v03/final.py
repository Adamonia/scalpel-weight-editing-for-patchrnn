import json
from cal import *
F0=torch.from_numpy(np.load('float_logits.npy')); base=M.load(); base.load_state_dict(torch.load('eq_strict.pt'))
c=calibrate(base,np.arange(0,300,2),1); L=run(c)
print('acc',acc(L),'kl',F.kl_div(L.log_softmax(1),F0.log_softmax(1),log_target=True,reduction='batchmean').item())
E=[]
for n,p in c.state_dict().items():
    if n.endswith('weight'):
        f=n.replace('.','_')+'.npy'; np.save(f,p.numpy()); E.append({"op":"tensor","name":n,"mode":"set","index":[None]*p.dim(),"file":f})
    else: E.append({"op":"vector","name":n,"axis":0,"mode":"set","values":p.tolist()})
json.dump(E,open('edits.json','w')); torch.save(c.state_dict(),'fixed.pt')
