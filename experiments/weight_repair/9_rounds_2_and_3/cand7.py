"""Guard-rule test repeated (PLAN7, study 9): the 12 candidate edits of study 5 for cases P, F and G. Definitions copied from main.py."""
import re;src=open("/home/claude/zoo/main.py").read()
from main7 import *
s0=src.index('def scaled');s1=src.index('for a in sys.argv');exec(src[s0:s1],globals())
for a in sys.argv[1:]:
    case,sd=a.rsplit('/',1);sd=int(sd);t=time.time();m,fw,X,y,sp,opts=get(case,sd);tag=a.replace('/','_').replace(':','_');n=sum(sp);X,y=X[:n],np.asarray(y[:n]);J=json.load(open(f'out/{tag}.json'));E=opts(copy.deepcopy(m),X[:300],y[:300])[J['repair']]
    C={'half strength':scaled(m,E,.5),'double strength':scaled(m,E,2.),'reversed':scaled(m,E,-1.),'first half of layers':E[:max(1,len(E)//2)],'second half of layers':E[len(E)//2:],'shuffled values 1':scaled(m,E,1.,1),'shuffled values 2':scaled(m,E,1.,2),'random scale 0.1':noise(m,E,1,.1),'random scale 0.3':noise(m,E,2,.3),'zero 20% of one layer 1':drop(m,3),'zero 20% of one layer 2':drop(m,4),'zero 20% of one layer 3':drop(m,5)}
    z=dict(np.load(f'out/{tag}.npz'))
    for k,e in C.items():
        try: z['cand '+k]=pred(apply(copy.deepcopy(m),e),fw,X)
        except Exception as ex: print('skip',tag,k,ex)
    np.savez_compressed(f'out9/{tag}.npz',**z);json.dump(J,open(f'out9/{tag}.json','w'));print(tag,' '.join('%s %.1f'%(k[5:],100*np.mean(v[600:]==y[600:])) for k,v in z.items() if k.startswith('cand')),'%.0fs'%(time.time()-t),flush=True)
