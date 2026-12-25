"""Part C: fine-tuning alone, published repair, output bias and full toolbox on the 14 models, with the cost of each."""
import sys,json,time,resource,os;from toolbox7 import *;from rounds14 import run_grid;from blind14 import CC;torch.set_num_threads(1)
class Cost:
    def __enter__(s): s.t,s.c=time.time(),time.process_time();return s
    def __exit__(s,*a): s.r=dict(wall=round(time.time()-s.t,1),cpu=round(time.process_time()-s.c,1),peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2))
for c in sys.argv[1:]:
    if os.path.exists(f'out/C_{c}.json'): continue
    case,sd=CC[c];m,fw,X,y,sp,opts=get(case,sd);n=sum(sp);X,y=X[:n],np.asarray(y[:n]).astype(int);D,G=slice(0,300),slice(300,600);acc=lambda p:100*float(np.mean(p[600:]==y[600:]));R={};C={}
    with torch.no_grad(): L=logit(m,fw,X)
    R['original']=L.argmax(1)
    with Cost() as e: R['bias']=(L+calib(L[D],y[D])).argmax(1)
    C['bias']=e.r
    with Cost() as e:
        O=opts(copy.deepcopy(m),X[D],y[D]);P={k:pred(apply(copy.deepcopy(m),E),fw,X) for k,E in O.items()};b=max(P,key=lambda k:np.mean(P[k][G]==y[G]));R['known']=P[b]
    C['known']=e.r
    with Cost() as e: t,R['toolbox'],k=toolbox(case,m,fw,X,y,sp)
    C['toolbox']=e.r
    q,rec,g,C['finetune']=run_grid(case,sd,m,fw,X,y);R['finetune']=pred(q,fw,X)
    np.savez_compressed(f'out/C_{c}.npz',y=y,**R);json.dump(dict(case=c,known=b,toolbox=t,options=k,recipe=[str(x) for x in rec],cost=C,params=sum(p.numel() for p in m.parameters())),open(f'out/C_{c}.json','w'));print(c,case,{a:round(acc(p),1) for a,p in R.items()},rec,C['finetune'],flush=True)
