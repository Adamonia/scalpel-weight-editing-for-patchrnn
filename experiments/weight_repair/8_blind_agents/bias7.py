"""Output-bias-only baseline for the older cases that the agents got (rule fixed in plan 7)."""
from main7 import *
for c,s in(('B',1),('C',1),('D:word',1),('E',1)):
    m,fw,X,y,sp,_=get5(c,s);n=sum(sp);L=logit(m,fw,X[:n]);y=np.asarray(y[:n]);p=(L+calib(L[:300],y[:300])).argmax(1);np.save(f"out/bias_{c.replace(':','_')}_{s}.npy",p);print(c,s,'%.1f'%(100*np.mean(p[600:]==y[600:])),flush=True)
