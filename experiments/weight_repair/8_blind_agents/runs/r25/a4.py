from cle import *
ref=model.load()
for lo in (1.,.5,.25,.05):
    m=copy.deepcopy(ref); T=cle(m,lo); a=acc(m,1); b=acc(m); biascorr(ref,m,T,x[:60]); print('lo',lo,'float',a,'6bit',b,'+bias corr',acc(m),flush=True)
m=copy.deepcopy(ref); biascorr(ref,m,{},x[:60]); print('bias corr only',acc(m))
