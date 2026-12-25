from cle import *
ref=model.load()
for lo,thr in ((.25,.002),(.25,.01),(.5,.03),(.7,.1)):
    m=copy.deepcopy(ref); T=cle(m,lo,thr=thr); a=acc(m,1); biascorr(ref,m,T,x[:60]); print('lo',lo,thr,'float',a,'+bias corr',acc(m),flush=True)
m=copy.deepcopy(ref); T=cle(m,.25,thr=.01)
import time
t=time.time(); N={n for n,k in convs(m) if k.weight.numel()<60000}; gptq(ref,m,T,x[:60],N); print('gptq small layers',len(N),acc(m),time.time()-t)
