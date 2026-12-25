import sys;sys.path.insert(0,'/home/claude/runs11/t18')
import model,torch,numpy as np
m=model.load();x,y,cn,t=model.diag();y=np.asarray(y)
X=torch.tensor(np.asarray(x),dtype=torch.float32)
with torch.no_grad():
    h1=torch.relu(m.l1(X));h2=torch.relu(m.l2(h1));pre3=m.l3(h2);h3=torch.relu(pre3)
dead=(h3.max(0).values==0).nonzero().flatten().numpy()
print('dead h3 idx',dead.tolist())
print('l3 bias on dead',np.round(m.l3.bias.data.numpy()[dead],3))
print('l3 bias on alive mean',float(m.l3.bias.data.numpy()[np.setdiff1d(np.arange(128),dead)].mean()))
print('pre3 max on dead',np.round(pre3.max(0).values.numpy()[dead],3))
print('out.weight norm on dead',np.round(m.out.weight.data.numpy()[:,dead].__abs__().sum(0),3))
print('out.weight col norm alive mean',float(m.out.weight.data.numpy()[:,np.setdiff1d(np.arange(128),dead)].__abs__().sum(0).mean()))
print('h2 dead count',int((h2.max(0).values==0).sum()))
