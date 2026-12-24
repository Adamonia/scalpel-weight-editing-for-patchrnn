import json,itertools,numpy as np;from scipy.stats import binomtest;from stat6 import holm;import blind7,blind8
T={}
for K,G,R,q in((json.load(open('grade_key.json')),json.load(open('/home/claude/grading/grades.json')),blind7.RUN,1),(json.load(open('grade_key9.json')),json.load(open('/home/claude/grading9/grades.json')),blind8.RUN,0)):
    for x,r in K.items(): c,l=R[r];T[(q or int(c[0]),c[-2:],l)]=(G[x]['grade'],G[x]['reason'],r)
LL=['haiku','sonnet','opus'];KS=[f'd{i}' for i in range(1,8)]
for nm,Q in(('confirmatory rounds 2+3',(2,3)),('all rounds',(1,2,3))):
    print('==',nm)
    for l in LL: g=[T[(q,k,l)][0] for q in Q for k in KS];print(l,'yes %d partly %d no %d of %d'%(g.count('yes'),g.count('partly'),g.count('no'),len(g)),'| healthy called healthy',sum(T[(q,h,l)][0]=='yes' for q in Q for h in('h1','h2','h3')),'of',3*len(Q))
    P=list(itertools.combinations(LL,2));p=[];tx=[]
    for a,b in P:
        A=np.array([T[(q,k,a)][0]=='yes' for q in Q for k in KS]);B=np.array([T[(q,k,b)][0]=='yes' for q in Q for k in KS]);x,y=int((B&~A).sum()),int((A&~B).sum());p.append(binomtest(x,x+y).pvalue if x+y else 1.);tx.append(f'{b} yes and {a} not: {x}, reverse {y}')
    for t,v in zip(tx,holm(p)): print(t,'p=%.4f'%v)
    for k in KS: print(k,{l:'/'.join(T[(q,k,l)][0] for q in Q) for l in LL})
for (q,k,l),v in sorted(T.items()):
    if v[0]!='yes': print(q,k,l,v)
