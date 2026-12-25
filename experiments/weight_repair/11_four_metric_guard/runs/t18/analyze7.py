import sys;sys.path.insert(0,'/home/claude/runs11/t18')
import model,torch,numpy as np
m=model.load();x,y,cn,t=model.diag();y=np.asarray(y);X=np.asarray(x,dtype=np.float32)
names=[l.split(' ',1)[1] for l in open('columns.txt').read().split('\n') if l.strip()]
Wc=m.l1.weight.detach().numpy()
for j in [51,52,53,54,34,35,59,62]:
    r=np.corrcoef(X[:,j],y)[0,1]
    print(names[j],'corr with label',round(float(r),3),'l1 col norm',round(float(np.linalg.norm(Wc[:,j])),3),'col sum',round(float(Wc[:,j].sum()),3),'pos frac',round(float((Wc[:,j]>0).mean()),2))
print('l1 col 51 max abs',round(float(np.abs(Wc[:,51]).max()),3),'median abs all cols',round(float(np.median(np.abs(Wc))),3))
