import sys;sys.path.insert(0,'/home/claude/runs11/t18')
import model,numpy as np
m=model.load();W=m.out.weight.detach().numpy();b=m.out.bias.detach().numpy()
for r in range(2): print('row',r,'mean',round(float(W[r].mean()),4),'std',round(float(W[r].std()),4),'min',round(float(W[r].min()),3),'max',round(float(W[r].max()),3))
w=W[1]-W[0];print('diff mean',round(float(w.mean()),4),'std',round(float(w.std()),4),'n negative',int((w<0).sum()))
print('corr of rows',round(float(np.corrcoef(W[0],W[1])[0,1]),3))
