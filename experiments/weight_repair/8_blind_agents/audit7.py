"""Opened files that do not belong to a running run. My own programs open files in the zoo folder at server start and in part A."""
import json,sys,re,collections
L=[json.loads(l) for l in open('/home/claude/zoo/access7.jsonl')];mine=('F_','G_','P_','E_','B_','C_','D_','Fh','Gh','Eh')
S=[(float(l.split()[0]),l.split()[2]) for l in open('/home/claude/zoo/blind7runs/waves.txt')]
c=collections.Counter();out=[]
for t,d,n,isd in L:
    near=any(0<=t-a<=60 for a,_ in S)
    if re.search(r'runs7/r\d\d$',d): 
        r=d[-3:];a=[x for x,q in S if q==r];ok=a and t>=a[0]
        if not ok: out.append((t,d,n,isd))
    elif not near: out.append((t,d,n,isd))
import time
for (d,n,i),k in collections.Counter((d,n,i) for t,d,n,i in out).most_common(60): print(k,d,n,'(folder)' if i else '')
