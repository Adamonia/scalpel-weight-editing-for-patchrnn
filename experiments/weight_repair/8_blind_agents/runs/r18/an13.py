import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1); pres=[]; acts=[]
    for l in m.l[:-1]:
        p=l(h).numpy(); pres.append(p); h=torch.relu(torch.from_numpy(p)); acts.append(h.numpy())
for L in range(8):
    P=pres[L]; mx=P.max(0); mu=P.mean(0); sd_=P.std(0)
    dead=mx<=0
    print('L',L,'n dead',dead.sum(),'dead max preact median %.3f'%np.median(mx[dead]) if dead.any() else '', 'alive max median %.3f'%np.median(mx[~dead]),
          'dead bias mean %.4f alive bias mean %.4f'%(m.l[L].bias.detach().numpy()[dead].mean() if dead.any() else 0, m.l[L].bias.detach().numpy()[~dead].mean()))
# dead layer 1 units: which of them are alive in the layer-0 pattern? check dead set of layer1 vs layer2
P=pres[1]; mx=P.max(0); d1=np.where(mx<=0)[0]
print('layer1 dead units',d1[:30].tolist())
# does layer0 output have negative-only regime? mean/std of layer0 act per unit
A0=acts[0]; print('layer0 act mean of unit means %.3f, frac units with mean<0.05: %d'%(A0.mean(), (A0.mean(0)<0.05).sum()))
