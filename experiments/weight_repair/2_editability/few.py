"""EXPLORATORY, after the holdout. Scored on the part of pl valid that no arm ever used."""
from ft2 import *; import task_common as TC, recipe as RC
REC={'word':(1,100,5,None,0),'sub':(.03,100,None,None,30),'char':(.01,100,5,None,3)}
used={u for p in('diag','guard') for u,_ in SP[p]};X=sorted({(u,y) for u,y,_ in load('pl-PL','valid') if u not in used});yx=[li[y] for _,y in X]
full=list(SP['diag'])
for rep in sys.argv[1].split(','):
    for sd in (0,1):
        C=cnts(rep);S=lambda n,D=None:f1(yx,logits(n,seqs(rep,[u for u,_ in X],D)).argmax(1).numpy())
        EN_=lambda n:score(n,rep,part=())['en']
        if sd==0: print('n',len(X))
        n0=load_net(rep,sd);print(rep,sd,'dict v1 %.1f'%S(n0,V1),flush=True)
        for k in (1,2,3):
            c=collections.Counter();d=[]
            for u,y in full:
                if c[y]<k: d.append((u,y));c[y]+=1
            SP['diag']=d;r,w,p,_,an=REC[rep];n=load_net(rep,sd);Ed.apply(n,{'op':'compose',**args(rep,V1,r,w,p,None,an)},lambda _:C)
            t=tune(rep,sd,'rows',.01,10,C);o='%s %d labels/intent=%d (%d) scalpel %.1f en %.1f | rows-ft %.1f en %.1f'%(rep,sd,k,len(d),S(n),EN_(n),S(t),EN_(t))
            print(o,flush=True);SP['diag']=full
