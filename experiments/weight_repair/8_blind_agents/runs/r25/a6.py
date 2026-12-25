from cle import *
import time
ref=model.load()
def run(tag,lo,thr,size,X,C=True):
    t=time.time(); m=copy.deepcopy(ref); T=cle(m,lo,thr=thr) if C else {}
    N={n for n,k in convs(m) if k.weight.numel()<size}; gptq(ref,m,T,X,N); print(tag,lo,thr,'rounded layers',len(N),'images',len(X),'acc',acc(m),'params',sum(k.weight.numel() for n,k in convs(m) if n in N),round(time.time()-t),flush=True)
run('cle',.5,.03,6e4,x[:60])
run('cle',.25,.002,6e4,x[:60])
run('cle',.5,.03,6e4,x[100:200])
run('no cle',1,0,6e4,x[:60],False)
run('cle',.5,.03,5e5,x[100:200])
